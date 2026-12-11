"""The three-step pipeline, shared by the CLI and the web server.

  1. Restricted A*  (f_ω = g + ω·H, Top-M)          -> a complete feasible partition
  2. Hill climbing  (best-improvement swaps, I_max)  -> run from R_HC distinct starting partitions
  3. DFS-BB         (UB = best hill-climbing cost)   -> better partition, optimal if it completes

The R_HC starting partitions come from restricted A* with different ω values and seeded
random tie-breaking among equal f_ω (see `run_settings`). Each restricted-A* run has an expansion
budget (`astar_expansions`); a run that reaches it is skipped. Expansions do not depend on the
computer, so neither does the result. A large safety time limit (`safety_time`) covers all runs
together; it is not meant to be reached, and when it is, the cut runs are reported.

With workers > 1 the runs are sent to a pool of processes at once, except the one with the
smallest ω (the longest search), which runs in this process: fast runs climb while slow ones are
still searching, and a thread collects their results meanwhile (live progress). The pool is then
reused by DFS-BB. With workers = 1 everything runs sequentially
in-process. With tracing on, every run records its own trace (in its own process), so the page
can show the run whose start led to the final partition. DFS-BB is drawn from its own run with
one worker; with several workers a separate one-process pass from the same UB draws its first
visits (dfbb.draw_dfbb), and the counters come from the real run. With bb_time = 0 DFS-BB is
skipped (restricted A* + hill climbing only).
"""
from __future__ import annotations

import threading
import time
from dataclasses import replace
from typing import Callable

from . import config as cfg
from .dfbb import dfbb, draw_dfbb
from .improve import hill_climb
from .problem import INF, Problem
from .search import Result, astar
from .tracing import AStarTrace, BnBTrace, HillClimbTrace

#: ω of run r is 1 + (ω − 1)·OMEGA_STEPS[r % len]: the inflation ω − 1 is scaled, so every ω_r > 1.
#: With the default ω = 3 the eight runs use ω_r = 3, 2.5, 2, 2.75, 3.5, 4, 5, 6. Runs after the
#: first also break ties at random. Varying ω is what makes the starts differ: exact ties in f_ω
#: are rare, so seeded tie-breaking alone gave identical partitions on the survey. Smaller ω gives
#: better starts but searches longer.
OMEGA_STEPS = (1.0, 0.75, 0.5, 0.875, 1.25, 1.5, 2.0, 2.5)
#: the methods of run_method, and those that run restricted A* (ω > 1 required)
METHODS = ("pipeline", "restricted", "hill", "astar", "dfbb")
RESTRICTED = ("pipeline", "restricted", "hill")


def check(prob: Problem, method: str, sc: cfg.SearchConfig) -> None:
    """Refuse a run that cannot work, with a plain message (ValueError): an unknown method, ω <= 1
    for restricted A* (it needs ω > 1; exact A* uses ω = 1 by design), or a
    problem where no valid partition can exist (Problem.infeasible_reason)."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if method in RESTRICTED and not sc.omega > 1:
        raise ValueError(f"restricted A* needs ω > 1 (got {sc.omega:g}; ω = 1 is exact A*)")
    reason = prob.infeasible_reason()
    if reason:
        raise ValueError(reason)


def run_settings(sc: cfg.SearchConfig) -> list[tuple[int, float, int | None]]:
    """(run, ω_r, tie seed) for the R_HC runs. Run 0 uses the default ω and canonical ties."""
    return [(r, 1.0 + (sc.omega - 1.0) * OMEGA_STEPS[r % len(OMEGA_STEPS)], None if r == 0 else sc.seed + r)
            for r in range(max(1, sc.r_hc))]


def safety_deadline(sc: cfg.SearchConfig) -> float | None:
    """Wall-clock safety deadline (time.time()) of the restricted-A* runs, from now."""
    return time.time() + sc.safety_time if sc.safety_time is not None else None


def limit_notes(runs: list[dict], sc: cfg.SearchConfig) -> list[str]:
    """Plain messages for runs that reached the expansion budget or were cut by the safety time limit."""
    out = []
    budget = [r["run"] for r in runs if r["astar_status"] == "budget"]
    late = [r["run"] for r in runs if r["astar_status"] == "limit"]

    def which(ids: list[int]) -> str:
        return f"{len(ids)} of {len(runs)} restricted-A* runs (run{'s' if len(ids) > 1 else ''} {', '.join(map(str, ids))})"
    if budget:
        out.append(f"{which(budget)} reached the expansion budget of {sc.astar_expansions:,} without a partition "
                   "and were skipped")
    if late:
        out.append(f"the safety time limit of {sc.safety_time:g} s was reached: {which(late)} were cut by the clock "
                   "and skipped, so this result may differ on another computer")
    return out


#: plain wording of a Result status (logs and the command line)
STATUS_TEXT = {"budget": "expansion budget reached", "limit": "safety time limit reached",
           "stopped": "stopped", "no_solution": "no partition"}


def start_and_climb(prob: Problem, sc: cfg.SearchConfig, r: int, omega: float, tie_seed: int | None,
                    trace_nodes: int | None = None,
                    should_stop: Callable[[], bool] | None = None,
                    deadline: float | None = None) -> tuple[int, Result, Result | None]:
    """One R_HC run: restricted A* with (ω_r, tie seed), then hill climbing from its partition.
    The A* run stops at its expansion budget (status "budget") or at the safety `deadline`
    (status "limit"); the run is then skipped (no climb).
    trace_nodes: record both searches (A* tree drawn up to that many nodes) in extra["trace"]."""
    a_prob = prob.with_bound(sc.astar_bound)
    a_tr = AStarTrace(a_prob, max_nodes=trace_nodes) if trace_nodes else None
    h_tr = HillClimbTrace(prob) if trace_nodes else None
    r1 = astar(a_prob, replace(sc, omega=omega), f"Restricted A* (run {r})", tracer=a_tr,
               tie_seed=tie_seed, should_stop=should_stop, deadline=deadline)
    if a_tr:
        r1.extra["trace"] = a_tr.to_dict()
    if not r1.groups:
        return r, r1, None
    r2 = hill_climb(prob, r1.groups, sc, tracer=h_tr, run=r, should_stop=should_stop)
    if h_tr:
        r2.extra["trace"] = h_tr.to_dict()
    return r, r1, r2


def run_pipeline(prob: Problem, sc: cfg.SearchConfig, log: Callable[[str], None] = print,
                 trace: bool = False, astar_nodes: int = 12000, bnb_nodes: int = 6000,
                 should_stop: Callable[[], bool] | None = None,
                 progress: Callable[[dict], None] | None = None) -> tuple[Result, dict]:
    """Run restricted A*, hill climbing and DFS-BB. Returns (final result, stages), stages = {"astar", "hill", "bnb",
    "runs"}. The "astar" and "hill" stages are the run whose start led to the best hill-climbing
    partition. With trace=True every run is recorded (the A* and hill-climbing stages carry the
    traces of that best run, stages["runs"] those of every run) and DFS-BB is drawn (its first
    `bnb_nodes` visits; see the module docstring)."""
    t0 = time.perf_counter()
    report = progress or (lambda _d: None)
    prob.table()        # one process: 0.4 s on the survey, 3.6 s with 16 spawned processes
    settings = run_settings(sc)
    trace_nodes = astar_nodes if trace else None
    runs: list[tuple[int, Result, Result | None]] = []
    sp = collector = None
    try:
        report({"algorithm": "astar", "runs_done": 0, "runs": len(settings)})
        deadline = safety_deadline(sc)
        local, pending = settings[0], None
        if len(settings) > 1 and sc.workers > 1:
            # This process runs the smallest ω (the longest search), so the longest run does not
            # wait for the worker processes to start.
            local = min(settings, key=lambda x: (x[1], x[0]))
            from .parallel import SearchPool, submit_runs
            sp = SearchPool(prob, sc.workers)
            pending = submit_runs(sp, [x for x in settings if x is not local], sc, deadline, trace_nodes)
        done: list = []                         # finished runs, for the live progress
        lock = threading.Lock()

        def finished(res) -> None:
            with lock:
                done.append(res)
                report({"algorithm": "hill", "runs_done": len(done), "runs": len(settings),
                        "best": _best_cost(done)})
        if pending is not None:                 # collect the worker runs while this process searches
            collector = _Collector(sp, pending, should_stop, finished)
        runs.append(start_and_climb(prob, sc, *local, trace_nodes=trace_nodes,
                                    should_stop=should_stop, deadline=deadline))
        finished(runs[-1])
        rest = [x for x in settings if x is not local]
        if collector is not None:
            runs = sorted(runs + collector.result(), key=lambda t: t[0])
        elif rest and not (should_stop and should_stop()):
            for st in rest:
                if should_stop and should_stop():
                    break
                runs.append(start_and_climb(prob, sc, *st, trace_nodes=trace_nodes, should_stop=should_stop,
                                            deadline=deadline))
                finished(runs[-1])
        for r, r1, r2 in runs:
            log(f"[run {r}] restricted A* (omega={r1.extra['omega']:g}): "
                + (f"cost {r1.cost:.3f}, {len(r1.groups)} groups, {r1.expanded} expansions, {r1.seconds:.1f}s"
                   if r1.groups else f"{STATUS_TEXT.get(r1.status, r1.status)} after {r1.expanded} expansions, "
                                     f"{r1.seconds:.1f}s, skipped")
                + (f" -> hill climbing {r2.cost:.3f} ({r2.extra['iterations']} swaps)" if r2 else ""))
        ok = [(r, r1, r2) for r, r1, r2 in runs if r2 is not None]
        stages: dict = {"runs": [{"run": r, "omega": r1.extra["omega"], "tie_seed": r1.extra["tie_seed"],
                                  "astar_cost": r1.cost, "astar_status": r1.status,
                                  "astar_expanded": r1.expanded,
                                  "astar_successors_evaluated": r1.successors_evaluated,
                                  "astar_added_to_frontier": r1.added_to_frontier,
                                  "astar_seconds": r1.seconds,
                                  "astar_groups": len(r1.groups),
                                  "hill_cost": r2.cost if r2 else INF,
                                  "hill_iterations": r2.extra["iterations"] if r2 else 0,
                                  "hill_seconds": r2.seconds if r2 else 0.0,
                                  **({"astar_trace": r1.extra.get("trace"),
                                      "hill_trace": r2.extra.get("trace") if r2 else None} if trace else {})}
                                 for r, r1, r2 in runs]}
        stages["notes"] = limit_notes(stages["runs"], sc)
        for note in stages["notes"]:
            log(("WARNING: " if "safety" in note else "note: ") + note)
        a0 = runs[0][1]
        if not ok:
            stages["astar"] = a0
            log("no starting partition: restricted A* found no solution in any run")
            return a0, stages
        best_r, best_a, best_h = min(ok, key=lambda t: (t[2].cost, t[0]))
        stages["astar"] = best_a
        stages["hill"] = Result("Hill climbing", best_h.groups, best_h.cost,
                                expanded=sum(t[2].extra["iterations"] for t in ok),
                                seconds=sum(t[2].seconds for t in ok),
                                extra={"best_run": best_r, "starts": len(ok), "omega": best_a.extra["omega"],
                                       "iterations": best_h.extra["iterations"], "run_seconds": best_h.seconds,
                                       "distinct_starts": len({tuple(sorted(t[1].groups)) for t in ok}),
                                       "trace": best_h.extra.get("trace")})
        stages["astar"].extra["best_run"] = best_r
        log(f"[1] restricted A*: best start cost {min(t[1].cost for t in ok):.3f} "
            f"({len(ok)}/{len(runs)} runs found a partition)")
        log(f"[2] hill climbing: cost {best_h.cost:.3f} ({len(best_h.groups)} groups, from run {best_r})")
        if sc.bb_time == 0 or (should_stop and should_stop()):     # hill climbing only, or stopped
            res = stages["hill"]
            res.extra["total_seconds"] = time.perf_counter() - t0
            return res, stages

        report({"algorithm": "bnb", "ub": best_h.cost})
        on_improve = lambda c, _g: report({"algorithm": "bnb", "ub": c})  # noqa: E731
        if sc.workers > 1:
            from .parallel import SearchPool, parallel_dfbb
            sp = sp or SearchPool(prob, sc.workers)
            r3 = parallel_dfbb(prob, sc, best_h.groups, should_stop, on_improve, sp=sp)
            if trace:
                report({"algorithm": "bnb_draw"})
                r3.extra["trace"] = {**draw_dfbb(prob, sc, best_h.groups, bnb_nodes), "drawing": "pass"}
        else:
            bb_tr = BnBTrace(prob, max_nodes=bnb_nodes) if trace else None
            r3 = dfbb(prob, sc, incumbent=best_h.groups, tracer=bb_tr, should_stop=should_stop,
                      on_improve=on_improve, progress=report)
            if bb_tr:
                r3.extra["trace"] = {**bb_tr.to_dict(), "drawing": "run"}
        stages["bnb"] = r3
        log(f"[3] DFS B&B: cost {r3.cost:.3f} ({r3.expanded} expansions, {r3.seconds:.1f}s, "
            f"{'proven optimal' if r3.optimal else r3.status + ', not proven optimal'})")
        res = r3 if r3.groups else stages["hill"]
        res.extra["total_seconds"] = time.perf_counter() - t0
        return res, stages
    finally:
        if collector is not None:
            collector.cancel()
        if sp is not None:
            sp.close()


def _best_cost(runs) -> float:
    costs = [r2.cost for _, _, r2 in runs if r2 is not None]
    return min(costs) if costs else INF


class _Collector:
    """Collects the R_HC runs of the worker processes in a thread while the main process runs its
    own search, so the live progress counts every finished run. The results are the same as
    collecting them afterwards; only the progress reports come earlier."""

    def __init__(self, sp, pending, should_stop, on_result):
        import multiprocessing as mp
        self.out: list = []
        self.error: BaseException | None = None
        self.cancelled = False

        def work() -> None:
            try:
                while not self.cancelled:
                    try:
                        res = pending.next(timeout=0.2)
                    except mp.TimeoutError:
                        if should_stop and should_stop():
                            sp.stop.value = 1         # the workers stop their searches
                        continue
                    except StopIteration:
                        return
                    self.out.append(res)
                    on_result(res)
            except BaseException as e:                # re-raised in the main thread by result()
                self.error = e
        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def result(self) -> list:
        """The runs of the workers, sorted by run (waits for the last one)."""
        self.thread.join()
        if self.error is not None:
            raise self.error
        return sorted(self.out, key=lambda t: t[0])

    def cancel(self) -> None:
        """End the thread (the pool is being closed)."""
        self.cancelled = True


def run_method(prob: Problem, method: str, sc: cfg.SearchConfig, log: Callable[[str], None] = print,
               trace: bool = False, astar_nodes: int = 12000, bnb_nodes: int = 6000,
               should_stop: Callable[[], bool] | None = None,
               progress: Callable[[dict], None] | None = None) -> tuple[Result, dict]:
    """method: pipeline | restricted | hill | astar (exact A*) | dfbb (DFS-BB from scratch).
    Raises ValueError (plain message) for a run that cannot work, see `check`."""
    check(prob, method, sc)
    if method in ("pipeline", "hill"):
        conf = sc if method == "pipeline" else replace(sc, bb_time=0.0)    # hill: no DFS-BB
        return run_pipeline(prob, conf, log, trace, astar_nodes, bnb_nodes, should_stop, progress)
    if method in ("restricted", "astar"):
        conf = sc if method == "restricted" else replace(sc, omega=1.0, top_m=None, guide=None, pool=None,
                                                         astar_expansions=None)
        a_prob = prob.with_bound(sc.astar_bound if method == "restricted" else sc.bound)
        tr = AStarTrace(a_prob, max_nodes=astar_nodes) if trace else None
        name = "Restricted A*" if method == "restricted" else "A* (exact)"
        res = astar(a_prob, conf, name, tracer=tr, should_stop=should_stop, deadline=safety_deadline(sc))
        if tr:
            res.extra["trace"] = tr.to_dict()
        log(f"{name}: {STATUS_TEXT.get(res.status, res.status)}, cost {res.cost:.3f}, {res.expanded} expansions, "
            f"{res.seconds:.1f}s"
            + (", optimal" if res.optimal else ""))
        return res, {"astar": res}
    if method == "dfbb":
        tr = BnBTrace(prob, max_nodes=bnb_nodes) if trace and sc.workers <= 1 else None
        res = dfbb(prob, sc, None, tracer=tr, should_stop=should_stop, progress=progress)
        if tr:
            res.extra["trace"] = {**tr.to_dict(), "drawing": "run"}
        elif trace:
            res.extra["trace"] = {**draw_dfbb(prob, sc, None, bnb_nodes), "drawing": "pass"}
        log(f"DFS B&B: {res.status}, cost {res.cost:.3f}, {res.expanded} expansions, {res.seconds:.1f}s"
            + (", proven optimal" if res.optimal else ""))
        return res, {"bnb": res}
    raise ValueError(f"unknown method {method!r}")
