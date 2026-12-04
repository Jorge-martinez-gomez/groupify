"""DFS Branch & Bound.

UB <- C(𝒫_HC). At a partial state R, prune if g(R) + H(R) >= UB with the unweighted, admissible
counting H (ω = 1). Otherwise generate every feasible group containing the anchor a(R), order the
children by c(G) + H(R \\ G) ascending and recurse depth-first. At a goal, a cheaper partition
replaces the incumbent and lowers UB. No ω, no Top-M. If the search completes, the incumbent is
a global optimum; with a time limit it is the best partition found (cost <= C(𝒫_HC)).

Implementation optimisations (none changes the result; see tests/test_speed.py):
  * children come from the precomputed group table and their H is computed in one vectorised
    pass (groups.py);
  * the bound of a child is tested as g + (c(G) + H(R\\G)) >= UB. Children are sorted by
    c(G) + H(R\\G) and floating-point addition is monotone, so the loop stops at the first child
    that fails the test: every later child would fail it too ("early break");
  * an optional transposition table skips a state already searched with a cheaper-or-equal g
    (safe: that earlier search already found every completion below the UB of that time, which
    is >= the current UB). It costs memory beyond the O(d) of a plain depth-first search;
    `transposition=False` gives the plain O(d) search.

Counters (whole run, by depth = groups closed): expanded; pruned by the bound (the child that
fails g + H >= UB, plus its later siblings skipped by the early break; children with
g + c(G) >= UB are discarded before they are scored and are not counted); already seen
(transposition table); complete partitions. The recorder (tracing.BnBTrace) sees exactly the
same search, so the counters are the same with and without it.
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Callable

import numpy as np

from .config import SearchConfig
from .problem import INF, Problem
from .search import Result, anchor_of, successors_reference

if TYPE_CHECKING:
    from .tracing import BnBTrace


#: Below this many cost-feasible candidates, children are filtered in plain Python (less
#: overhead than numpy for tiny arrays); above it, the vectorised path is used. Same result.
SMALL_BRANCH = 24


class LocalBound:
    """Upper bound UB of a sequential search."""

    def __init__(self, value: float):
        self.value = value

    def get(self) -> float:
        """Current UB."""
        return self.value

    def offer(self, value: float) -> bool:
        """Lower UB to `value` if it is better; True if it was."""
        if value < self.value:
            self.value = value
            return True
        return False


class Stop(Exception):
    """Raised inside the recursion when the time limit or a stop request is reached."""


class BranchAndBound:
    """One depth-first branch-and-bound search (or one subtree of it, for the parallel version)."""

    def __init__(self, prob: Problem, cfg: SearchConfig, bound, deadline: float | None = None,  # time.time()
                 tracer: BnBTrace | None = None, should_stop: Callable[[], bool] | None = None,
                 on_improve: Callable[[float, list[int]], None] | None = None,
                 progress: Callable[[dict], None] | None = None):
        self.prob, self.cfg, self.bound = prob, cfg, bound
        self.progress, self._last_report = progress, 0.0
        self.deadline, self.tracer, self.should_stop = deadline, tracer, should_stop
        self.on_improve = on_improve
        self.table = prob.table()
        self.seen: dict[int, float] = {}
        self.best_groups: list[int] = []
        self.best_cost = INF
        self.stats = {"expanded": 0, "visited": 0, "pruned_bound": 0, "cut_by_break": 0,
                      "pruned_seen": 0, "goals": 0}
        #: whole-run counters by depth (groups closed), see depth_rows
        self.by_depth: dict[int, list[int]] = {}
        self._tick = -1                                     # the first call checks the limits

    # ------------------------------------------------------------ children
    def children(self, s: int, g: float | None = None) -> list[tuple]:
        """Children of s sorted by c(G) + H(R\\G) (ties by G): lists (G, c, H, key).

        With g given, children with g + c(G) >= UB are dropped before H is computed: since
        H >= 0 and float addition is monotone, g + (c + H) >= g + c >= UB, so they would fail
        the bound test anyway (UB only decreases). This changes nothing but the work done."""
        prob = self.prob
        R, k_left = prob.R_of(s), prob.groups_left(s)
        if self.table is None:                              # N > 64: plain path
            kids = [(G, c, prob.h(s2)) for G, c, s2 in successors_reference(prob, s)]
            kids = [(G, c, h, c + h) for G, c, h in kids if h != INF]
            kids.sort(key=lambda k: (k[3], k[0]))
            return kids
        if prob.fixed_k and k_left <= 0:
            return []
        a = anchor_of(prob, R)
        if g is not None:
            ub = self.bound.get()
            if self.table.cost_prefix(a, g, ub) <= SMALL_BRANCH:
                return self._few_children(R, k_left, a, g, ub)
        sel = self.table.children(R, a, k_left, g=g, ub=None if g is None else self.bound.get())
        if len(sel) == 0:
            return []
        h = self.table.child_bounds(R, k_left, sel, prob.bound == "strong")
        ok = h != INF
        sel, h = sel[ok], h[ok]
        c = self.table.cost[sel]
        key = c + h
        m = self.table.mask[sel]
        order = np.lexsort((m, key))
        return list(zip(m[order].tolist(), c[order].tolist(), h[order].tolist(), key[order].tolist()))

    def _few_children(self, R: int, k_left: int, a: int, g: float, ub: float):
        """Same as the vectorised path, for a handful of candidates: plain Python filtering and
        the cached scalar H (bit-identical to GroupTable.child_bounds, see the tests)."""
        prob, p = self.prob, self.prob.p
        masks, costs, sizes = self.table.py_lists(a)
        not_r = prob.ds.full_mask & ~R
        n = R.bit_count()
        rest_ok = self.table.rest_ok
        kids = []
        for idx in range(self.table.cost_prefix(a, g, ub)):
            G = masks[idx]
            if G & not_r:
                continue
            c = costs[idx]
            if not g + c < ub:
                continue
            rest = n - sizes[idx]
            if prob.fixed_k:
                if not (k_left - 1) * p.A <= rest <= (k_left - 1) * p.B:
                    continue
            elif not rest_ok[rest]:
                continue
            h = prob.h(prob.pack(R ^ G, k_left - 1))
            if h != INF:
                kids.append((G, c, h, c + h))
        kids.sort(key=lambda k: (k[3], k[0]))
        return kids

    # -------------------------------------------------------------- search
    def _check_limits(self) -> None:
        self._tick += 1
        if self._tick & 31:
            return
        if self.deadline is not None and time.time() > self.deadline:
            raise Stop("limit")
        if self.should_stop and self.should_stop():
            raise Stop("stopped")
        if self.progress and time.time() - self._last_report > 0.25:
            self._last_report = time.time()
            self.progress({"algorithm": "bnb", "expanded": self.stats["expanded"], "ub": self.bound.get()})

    def _drawn(self) -> None:
        """A drawing pass (tracer.stop_when_full) ends once its drawing is full."""
        if self.tracer.stop_when_full and self.tracer.full:
            raise Stop("drawn")

    def run(self, s: int, g: float, path: list[int], depth: int = 0, nid: int = -1) -> None:
        """Search the subtree of state s (reached with cost g along `path`), which already
        passed its bound test. Raises Stop on the time limit or a stop request."""
        self._check_limits()
        prob, tr, st = self.prob, self.tracer, self.stats
        st["expanded"] += 1
        R, k_left = prob.R_of(s), prob.groups_left(s)
        kids = self.children(s, g)                          # the same with and without the tracer
        if tr:
            tr.status(nid, "expanded", kids=len(kids))
        dc = self.by_depth.get(depth + 1)
        if dc is None:
            dc = self.by_depth[depth + 1] = [0, 0, 0, 0, 0]
        for pos, (G, c, h, key) in enumerate(kids):
            ub = self.bound.get()
            if g + key >= ub:                               # bound: g(R') + H(R') >= UB
                cut = len(kids) - pos - 1                   # later siblings: early break
                st["pruned_bound"] += 1
                st["cut_by_break"] += cut
                dc[1] += 1
                dc[2] += cut
                if tr:
                    cid = tr.enter(nid, depth + 1, G, c, g + c, h, ub, R ^ G)
                    tr.status(cid, "pruned_bound", cut=cut)
                    self._drawn()
                break
            st["visited"] += 1
            g2 = g + c
            R2 = R ^ G
            path.append(G)
            if R2 == 0:                                     # goal
                st["goals"] += 1
                dc[4] += 1
                improved = self.bound.offer(g2)
                if improved:
                    self.best_cost, self.best_groups = g2, list(path)
                    if self.on_improve:
                        self.on_improve(g2, list(path))
                if tr:
                    cid = tr.enter(nid, depth + 1, G, c, g2, 0.0, ub, R2)
                    if improved:
                        tr.incumbent(g2, path)
                    tr.status(cid, "goal_improved" if improved else "goal")
                    self._drawn()
                path.pop()
                continue
            s2 = prob.pack(R2, k_left - 1)
            cid = tr.enter(nid, depth + 1, G, c, g2, h, ub, R2) if tr else -1
            if self.cfg.transposition:
                if self.seen.get(s2, INF) <= g2:            # searched before with g' <= g
                    st["pruned_seen"] += 1
                    dc[3] += 1
                    if tr:
                        tr.status(cid, "pruned_seen")
                        self._drawn()
                    path.pop()
                    continue
                if len(self.seen) < self.cfg.max_seen:
                    self.seen[s2] = g2
            dc[0] += 1
            if tr:
                tr.status(cid, "expanded")                  # its children: set by run()
                self._drawn()
            self.run(s2, g2, path, depth + 1, cid)
            path.pop()


def dfbb(prob: Problem, cfg: SearchConfig = SearchConfig(bb_time=None), incumbent: list[int] | None = None,
         tracer: BnBTrace | None = None, should_stop: Callable[[], bool] | None = None,
         on_improve: Callable[[float, list[int]], None] | None = None,
         progress: Callable[[dict], None] | None = None) -> Result:
    """Sequential DFS branch & bound from the incumbent partition (e.g. the hill-climbing result).

    Exact: `optimal` is True only if the search finished (no time limit hit, no stop request)."""
    if cfg.workers > 1 and tracer is None:
        from .parallel import parallel_dfbb
        return parallel_dfbb(prob, cfg, incumbent, should_stop, on_improve)   # progress via on_improve
    t0 = time.perf_counter()
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10_000))
    ub0 = prob.total_cost(incumbent) if incumbent else INF
    bound = LocalBound(ub0)
    deadline = time.time() + cfg.bb_time if cfg.bb_time is not None else None   # wall clock: comparable across processes
    bb = BranchAndBound(prob, cfg, bound, deadline, tracer, should_stop, on_improve, progress)
    if incumbent:
        bb.best_groups, bb.best_cost = list(incumbent), ub0
        if tracer:
            tracer.incumbent(ub0, incumbent)
    start = prob.start_state()
    h0 = prob.h(start)
    status = "ok"
    root = tracer.enter(-1, 0, 0, 0.0, 0.0, h0, ub0, prob.R_of(start)) if tracer else -1
    if h0 == INF:
        status = "no_solution" if not incumbent else "ok"
        if tracer:
            tracer.status(root, "pruned_bound")
    elif h0 >= bound.get():                                  # root pruned: incumbent is optimal
        bb.stats["pruned_bound"] += 1
        bb.by_depth[0] = [0, 1, 0, 0, 0]
        if tracer:
            tracer.status(root, "pruned_bound")
    else:
        bb.by_depth[0] = [1, 0, 0, 0, 0]
        try:
            bb.run(start, 0.0, [], 0, root)
        except Stop as e:
            status = str(e)
    done = status == "ok"
    found = bool(bb.best_groups)
    if not found and done:
        status = "no_solution"
    return Result("DFS B&B", bb.best_groups, bb.best_cost if found else INF,
                  expanded=bb.stats["expanded"], seconds=time.perf_counter() - t0,
                  optimal=done and found,
                  status=status if found or not done else "no_solution",
                  extra={**bb.stats, "seen_entries": len(bb.seen), "start_ub": ub0,
                         "improved": found and bb.best_cost < ub0, "workers": 1,
                         "root_h": h0, "by_depth": depth_rows(bb.by_depth),
                         "visits": visits(depth_rows(bb.by_depth))})


def depth_rows(by_depth: dict[int, list[int]]) -> list[dict]:
    """Counters by depth (groups closed) as rows for the page: expanded; pruned_bound (failed
    g + H >= UB) and cut (later siblings skipped by the early break), together "pruned by the
    bound"; pruned_seen (already seen, transposition table); goals (complete partitions)."""
    return [{"depth": d, "expanded": v[0], "pruned_bound": v[1], "cut": v[2], "pruned_seen": v[3],
             "goals": v[4]} for d, v in sorted(by_depth.items()) if any(v)]


def visits(rows: list[dict]) -> int:
    """Nodes whose bound was tested (as BnBTrace counts them): the root and every child tried."""
    return sum(r["expanded"] + r["pruned_bound"] + r["pruned_seen"] + r["goals"] for r in rows)


def draw_dfbb(prob: Problem, cfg: SearchConfig, incumbent: list[int] | None, max_nodes: int = 6000) -> dict:
    """Drawing of a DFS-BB run that used several processes: the first `max_nodes` visits of a
    one-process DFS-BB from the same incumbent (same UB), in depth-first order. It stops as soon
    as the drawing is full, so it is cheap and deterministic. It changes nothing in the real run."""
    from .tracing import BnBTrace
    tr = BnBTrace(prob, max_nodes, stop_when_full=True)
    dfbb(prob, replace(cfg, workers=1, bb_time=None), incumbent, tracer=tr)
    return tr.to_dict()
