"""Process-based parallelism (multiprocessing with the `spawn` start method on every platform).

Threads cannot help: the searches are CPU-bound Python and the GIL serialises them. Each worker
process rebuilds the Problem (and its group table) once, in the pool initializer, from the
picklable (Dataset, Params, bound) triple.

* R_HC runs: the restricted-A* + hill-climbing runs are independent; one task per run.
* DFS-BB: the tree is split into subtrees (the root's children, or level 2 when there are too
  few for good load balancing) that run as tasks in DFS order. The processes share UB through a
  `multiprocessing.RawValue` (read without locking before every bound test) and a lock that
  serialises improvements. A shared flag stops every worker. The result is optimal only if every
  subtree finished.
* Group precomputation: split by anchor (see groups.GroupTable).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from typing import TYPE_CHECKING, Callable

from .config import SearchConfig
from .problem import INF, Problem

if TYPE_CHECKING:
    from .search import Result

_W: dict = {}                       # per-process state of a worker


def context() -> mp.context.SpawnContext:
    """The `spawn` multiprocessing context (portable: Windows, macOS, Linux)."""
    return mp.get_context("spawn")


def default_workers() -> int:
    """Number of worker processes by default: os.cpu_count()."""
    return os.cpu_count() or 1


def map_unordered(fn: Callable, args_list: list, workers: int) -> list:
    """Run fn over args_list in a short-lived pool; results in completion order."""
    with context().Pool(min(workers, len(args_list))) as pool:
        return list(pool.imap_unordered(fn, args_list))


class SharedBound:
    """UB shared by every process: lock-free reads, locked compare-and-set on improvement."""

    def __init__(self, value, lock):
        self.value, self.lock = value, lock

    def get(self) -> float:
        """Current UB (a stale read only means less pruning, never a wrong prune)."""
        return self.value.value

    def offer(self, x: float) -> bool:
        """Lower UB to x if x is better; True if this call lowered it."""
        if x >= self.value.value:
            return False
        with self.lock:
            if x < self.value.value:
                self.value.value = x
                return True
        return False


# ------------------------------------------------------------------- pool
class SearchPool:
    """A pool of workers that each hold the Problem, plus the shared UB and stop flag."""

    def __init__(self, prob: Problem, workers: int):
        ctx = context()
        self.workers = workers
        self.ub = ctx.RawValue("d", INF)
        self.lock = ctx.Lock()
        self.stop = ctx.RawValue("b", 0)
        self.pool = ctx.Pool(workers, initializer=_init_worker,
                             initargs=(prob.ds, prob.p, prob.bound, self.ub, self.lock, self.stop))

    def close(self) -> None:
        """Terminate the worker processes."""
        self.pool.terminate()
        self.pool.join()

    def __enter__(self) -> "SearchPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _init_worker(ds, params, bound, ub, lock, stop) -> None:
    prob = Problem(ds, params, bound)
    prob.table()
    _W.update(prob=prob, bound=SharedBound(ub, lock), stop=stop, seen={})


def _poll(it, should_stop, on_tick, flag):
    """Iterate an imap iterator, polling should_stop / on_tick between results."""
    while True:
        try:
            yield it.next(timeout=0.2)
        except mp.TimeoutError:
            if should_stop and should_stop():
                flag.value = 1
            if on_tick:
                on_tick()
        except StopIteration:
            return


# --------------------------------------------------------------- R_HC runs
def _run_task(args):
    from .pipeline import start_and_climb
    r, omega, tie_seed, sc, deadline, trace_nodes = args
    stop = _W["stop"]
    return start_and_climb(_W["prob"], sc, r, omega, tie_seed, trace_nodes=trace_nodes,
                           should_stop=lambda: bool(stop.value), deadline=deadline)


def submit_runs(sp: SearchPool, runs: list[tuple[int, float, int | None]], sc: SearchConfig,
                deadline: float | None = None, trace_nodes: int | None = None):
    """Start the R_HC runs in the pool and return at once (an unordered result iterator, read by
    pipeline._Collector while the main process runs its own search).
    Smallest ω first: those runs search longest, so with fewer workers than runs they get a worker
    straight away while the fast runs share the others. Each run stops at `deadline`; with
    trace_nodes each run records its searches (see pipeline.start_and_climb)."""
    sp.stop.value = 0
    order = sorted(runs, key=lambda x: (x[1], x[0]))
    return sp.pool.imap_unordered(_run_task, [(r, w, t, sc, deadline, trace_nodes) for r, w, t in order])


# ------------------------------------------------------------------ DFS-BB
def _bb_task(args):
    from .dfbb import BranchAndBound, Stop
    path, g, test, sc, deadline = args
    prob, bound, stop = _W["prob"], _W["bound"], _W["stop"]
    t0 = time.perf_counter()
    if stop.value:
        return "stopped", INF, [], {}, 0.0
    if deadline is not None and time.time() > deadline:
        return "limit", INF, [], {}, 0.0
    if test >= bound.get():                                   # re-test with the current UB
        pruned = {"pruned_bound": 1, "by_depth": {len(path): [0, 1, 0, 0, 0]}}
        return "pruned", INF, [], pruned, time.perf_counter() - t0
    bb = BranchAndBound(prob, sc, bound, deadline, should_stop=lambda: bool(stop.value))
    bb.seen = _W["seen"]                                      # one table per process
    R = prob.ds.full_mask
    for G in path:
        R ^= G
    s = prob.pack(R, (prob.p.K - len(path)) if prob.fixed_k else None)
    bb.by_depth[len(path)] = [1, 0, 0, 0, 0]                 # this task's node is expanded here
    try:
        bb.run(s, g, list(path), len(path))
        status = "ok"
    except Stop as e:
        status = str(e)
    return status, bb.best_cost, bb.best_groups, {**bb.stats, "by_depth": bb.by_depth}, time.perf_counter() - t0


def split_tasks(prob: Problem, sc: SearchConfig, ub: float, workers: int
                ) -> tuple[list[tuple], list[tuple], dict[int, list[int]]]:
    """Frontier of subtrees in DFS order: (path, g, test value g_parent + c + H) for the root's
    children, refined to level 2 when there are fewer than 4 tasks per worker. Returns the tasks,
    the goals met while splitting as (cost, path), and the counters by depth of the nodes expanded
    while splitting (same rules and layout as dfbb.BranchAndBound: the tasks themselves are
    counted by the workers)."""
    from .dfbb import BranchAndBound, LocalBound
    bb = BranchAndBound(prob, sc, LocalBound(ub))
    tasks, goals = [([], 0.0, 0.0)], []
    by_depth: dict[int, list[int]] = {}
    for _ in range(2):
        if len(tasks) >= 4 * workers:
            break
        nxt = []
        for path, g, _test in tasks:
            d = len(path)
            by_depth.setdefault(d, [0, 0, 0, 0, 0])[0] += 1    # expanded while splitting
            row = by_depth.setdefault(d + 1, [0, 0, 0, 0, 0])
            R = prob.ds.full_mask
            for G in path:
                R ^= G
            s = prob.pack(R, (prob.p.K - len(path)) if prob.fixed_k else None)
            kids, dropped = bb.children(s, g)
            for pos, (G, c, h, key, _sums) in enumerate(kids):
                if g + key >= bb.bound.get():
                    row[1] += 1
                    row[2] += len(kids) - pos - 1 + dropped
                    break
                if R ^ G == 0:
                    row[4] += 1
                    goals.append((g + c, path + [G]))
                    bb.bound.offer(g + c)
                    continue
                nxt.append((path + [G], g + c, g + key))
            else:
                if dropped:                                    # see dfbb.BranchAndBound.run
                    row[1] += 1
                    row[2] += dropped - 1
        tasks = nxt
    return tasks, goals, by_depth


def parallel_dfbb(prob: Problem, cfg: SearchConfig, incumbent: list[int] | None = None,
                  should_stop: Callable[[], bool] | None = None,
                  on_improve: Callable[[float, list[int]], None] | None = None,
                  sp: SearchPool | None = None) -> Result:
    """DFS-BB with cfg.workers processes sharing UB. Same optimum as the sequential version.
    The counters by depth cover the whole run (the split levels and every subtree); the totals
    are their sums. extra["improvements"]: every lowering of UB seen by this process, with its time."""
    from .dfbb import depth_rows, visits
    from .search import Result
    t0 = time.perf_counter()
    deadline = time.time() + cfg.bb_time if cfg.bb_time is not None else None
    ub0 = prob.total_cost(incumbent) if incumbent else INF
    best_cost, best_groups = ub0, list(incumbent or [])
    h0 = prob.h(prob.start_state())
    extra = {"start_ub": ub0, "workers": cfg.workers, "root_h": h0}
    if h0 == INF or h0 >= ub0:
        found = bool(best_groups)
        rows = depth_rows({0: [0, 1, 0, 0, 0]}) if found else []
        return Result("DFS B&B", best_groups, best_cost if found else INF, seconds=time.perf_counter() - t0,
                      optimal=found, status="ok" if found else "no_solution",
                      extra={**extra, "improved": False, "by_depth": rows, "visits": visits(rows),
                             "pruned_bound": 1 if found else 0, "cut_by_break": 0, "pruned_seen": 0, "goals": 0,
                             "tasks": 0, "improvements": []})
    tasks, goals, by_depth = split_tasks(prob, cfg, ub0, cfg.workers)
    improvements: list[dict] = []

    def improved(c: float) -> None:
        improvements.append({"cost": c, "seconds": round(time.perf_counter() - t0, 3)})
    for c, path in goals:
        if c < best_cost:
            best_cost, best_groups = c, path
            improved(c)
            if on_improve:
                on_improve(c, path)
    own = sp is None
    sp = sp or SearchPool(prob, cfg.workers)
    status = "ok"
    try:
        sp.ub.value = best_cost
        sp.stop.value = 0
        seen_ub = [best_cost]

        def tick():                                           # live progress: UB fell in a worker
            if sp.ub.value < seen_ub[0]:
                seen_ub[0] = sp.ub.value
                improved(seen_ub[0])
                if on_improve:
                    on_improve(seen_ub[0], None)              # its groups arrive with the task
        it = sp.pool.imap_unordered(_bb_task, [(p, g, t, cfg, deadline) for p, g, t in tasks], chunksize=1)
        for st, cost, groups, s, _sec in _poll(it, should_stop, tick, sp.stop):
            for d, v in s.pop("by_depth", {}).items():
                row = by_depth.setdefault(d, [0, 0, 0, 0, 0])
                for k in range(5):
                    row[k] += v[k]
            if st in ("limit", "stopped"):
                status = st if status == "ok" else status
                sp.stop.value = 1                             # the remaining tasks return at once
            if groups and cost < best_cost:
                best_cost, best_groups = cost, groups
                if cost < seen_ub[0]:
                    seen_ub[0] = cost
                    improved(cost)
                if on_improve:
                    on_improve(cost, groups)
        if should_stop and should_stop():
            status = "stopped"
        sp.stop.value = 0
    finally:
        if own:
            sp.close()
    found = bool(best_groups)
    done = status == "ok"
    rows = depth_rows(by_depth)
    stats = {k: sum(r[k] for r in rows) for k in ("expanded", "pruned_bound", "pruned_seen", "goals")}
    stats["cut_by_break"] = sum(r["cut"] for r in rows)
    return Result("DFS B&B", best_groups, best_cost if found else INF, expanded=stats["expanded"],
                  seconds=time.perf_counter() - t0,
                  optimal=done and found, status=status if found or not done else "no_solution",
                  extra={**stats, **extra, "improved": found and best_cost < ub0, "tasks": len(tasks),
                         "by_depth": rows, "visits": visits(rows), "improvements": improvements})
