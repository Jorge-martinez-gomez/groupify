"""Successor function and A* (exact and restricted) over "close one complete group at a time".

State  : the set R of unassigned students (+ groups still to form with the optional fixed K).
Action : a valid group G ⊆ R that contains the anchor a(R) and leaves a partitionable remainder.
Cost   : c(G).   Goal: R = ∅.   Priority: f_ω(R) = g(R) + ω·H(R).

Exact A* (ω = 1, no Top-M) is optimal because H is admissible. Restricted A* (the default)
uses ω > 1 and keeps only the Top-M successors of every expansion, ranked by f_ω.

Ties are broken canonically (by group bitmask, then insertion order), so the precomputed-table
path and the plain recursive path return the same result. With `tie_seed` the ties are broken
at random instead (the R_HC starting partitions of hill climbing).
"""
from __future__ import annotations

import heapq
import random
import time
from dataclasses import dataclass, field
from itertools import count
from typing import TYPE_CHECKING, Callable

import numpy as np

from .bits import members, popcount
from .config import SearchConfig
from .problem import INF, Problem

if TYPE_CHECKING:
    from .tracing import AStarTrace


@dataclass
class Result:
    """Outcome of one search (restricted A*, hill climbing, DFS-BB, ...).

    expanded: A*: states expanded; hill climbing: swaps applied; DFS-BB: nodes expanded (its other
    counters are in `extra`: visits, pruned_bound, cut_by_break, pruned_seen, goals).
    A* only, summed over all expansions:
      successors_evaluated: valid successors scored with f_ω (successors with H = ∞, whose
        students left cannot form valid groups, are not counted), before Top-M;
      added_to_frontier: states added to the frontier: the successors kept by Top-M (all of
        them without Top-M) whose set R was not already reached with a lower or equal g.
    """
    method: str
    groups: list[int]            # group bitmasks ([] if nothing was found)
    cost: float
    expanded: int = 0
    successors_evaluated: int = 0
    added_to_frontier: int = 0
    seconds: float = 0.0
    optimal: bool = False        # True only if the run is exact AND finished
    status: str = "ok"           # ok | no_solution | budget (A* expansion budget) | limit (time) | stopped
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------- successors
def anchor_of(prob: Problem, R: int) -> int:
    """Anchor a(R): the first student of R in the anchor order (most constrained)."""
    for i in prob.ds.order:
        if R >> i & 1:
            return i
    raise ValueError("empty state has no anchor")


def pool_mask(prob: Problem, R: int, a: int, pool: int | None) -> int | None:
    """Optional "candidate pool": the anchor plus the `pool` students of R sharing most slots
    with it (ties: lower index). None = no restriction."""
    ds = prob.ds
    others = members(R & ds.compat[a])
    if pool is None or len(others) <= pool:
        return None
    others.sort(key=lambda j: (-popcount(ds.slots[a] & ds.slots[j]), j))
    m = 1 << a
    for j in others[:pool]:
        m |= 1 << j
    return m


def successors_reference(prob: Problem, s: int, pool: int | None = None) -> list[tuple[int, float, int]]:
    """Plain recursive successor function (reference for the group table; works for any N).

    Returns (G, c(G), next state) for every valid G containing the anchor, sorted by G.
    """
    ds, p = prob.ds, prob.p
    R = prob.R_of(s)
    k_left = prob.groups_left(s)
    if prob.fixed_k and k_left <= 0:
        return []
    n = popcount(R)
    a = anchor_of(prob, R)
    allowed = pool_mask(prob, R, a, pool)
    others = members(R & ds.compat[a] & (allowed if allowed is not None else -1))
    found: list[tuple[int, float, int]] = []

    def extend(G: int, size: int, common: int, start: int) -> None:
        if size >= p.A and prob.remainder_ok(n - size, k_left - 1):
            found.append((G, prob.cost(G), prob.pack(R ^ G, k_left - 1)))
        if size == p.B:
            return
        for idx in range(start, len(others)):
            j = others[idx]
            c2 = common & ds.slots[j]
            if popcount(c2) >= p.alpha:
                extend(G | 1 << j, size + 1, c2, idx + 1)

    extend(1 << a, 1, ds.slots[a], 0)
    found.sort(key=lambda t: t[0])
    return found


def successors(prob: Problem, s: int, pool: int | None = None) -> list[tuple[int, float, int]]:
    """Succ(R): (G, c(G), R \\ G) for every valid group G that contains a(R), sorted by G.
    Uses the precomputed group table when available (identical result)."""
    table = prob.table()
    if table is None:
        return successors_reference(prob, s, pool)
    R, k_left = prob.R_of(s), prob.groups_left(s)
    if prob.fixed_k and k_left <= 0:
        return []
    a = anchor_of(prob, R)
    sel = table.children(R, a, k_left, pool_mask(prob, R, a, pool))
    sel = sel[np.argsort(table.mask[sel], kind="stable")]           # sorted by G
    return [(G, c, prob.pack(R ^ G, k_left - 1))
            for G, c in zip(table.mask[sel].tolist(), table.cost[sel].tolist())]


def scored_children(prob: Problem, s: int, pool: int | None = None) -> tuple[list[int], list[float], list[float]]:
    """(groups, costs, H of the child states) of state s, sorted by group mask; H = INF for
    children with no completion. Vectorised with the group table, plain loop otherwise."""
    table = prob.table()
    R, k_left = prob.R_of(s), prob.groups_left(s)
    if table is None:
        succ = successors_reference(prob, s, pool)
        return [G for G, _, _ in succ], [c for _, c, _ in succ], [prob.h(s2) for _, _, s2 in succ]
    if prob.fixed_k and k_left <= 0:
        return [], [], []
    a = anchor_of(prob, R)
    sel = table.children(R, a, k_left, pool_mask(prob, R, a, pool))
    sel = sel[np.argsort(table.mask[sel], kind="stable")]           # sorted by G
    hs = table.child_bounds(R, k_left, sel, prob.bound)
    return table.mask[sel].tolist(), table.cost[sel].tolist(), hs.tolist()


def calibrate_guide(prob: Problem, quantile: float = 0.25) -> float:
    """Optional "guide auto": typical cost of one group (a low quantile of the root successors)."""
    costs = sorted(c for _, c, _ in successors(prob, prob.start_state()))
    return costs[int(quantile * (len(costs) - 1))] if costs else 0.0


# ------------------------------------------------------------------- A*
def astar(prob: Problem, cfg: SearchConfig = SearchConfig(omega=1.0, top_m=None, astar_expansions=None),
          name: str = "A*", tracer: AStarTrace | None = None, tie_seed: int | None = None,
          should_stop: Callable[[], bool] | None = None, deadline: float | None = None) -> Result:
    """A* with f_ω = g + ω·H. Exact (optimal) when ω = 1, top_m is None and no optional setting is on.

    cfg.omega, cfg.top_m: ω and M (Top-M). cfg.astar_expansions: expansion budget; a run that
    reaches it stops with status "budget" (the same on every computer).
    deadline: wall-clock safety limit (time.time()); the run then stops with status "limit".
    Optional: cfg.guide (adds guide·k_low to H, not admissible), cfg.pool (candidate pool).
    tie_seed: None = canonical tie-breaking; an int = seeded random tie-breaking among equal f_ω.
    """
    t0 = time.perf_counter()
    start = prob.start_state()
    omega, top_m = cfg.omega, cfg.top_m
    exact = omega == 1.0 and top_m is None and cfg.pool is None and cfg.guide is None
    guide = calibrate_guide(prob) if cfg.guide == "auto" else float(cfg.guide or 0.0)
    rng = random.Random(tie_seed) if tie_seed is not None else None
    extra = {"omega": omega, "top_m": top_m, "guide": guide, "tie_seed": tie_seed}

    def hh(s: int, h: float) -> float:                       # H, plus the guide term if enabled
        return h if (h == INF or not guide) else h + guide * prob.k_lo(s)

    # numpy ranking (same floats, same order) when there is a table and no guide term
    vector = not guide and prob.table() is not None
    h0 = hh(start, prob.h(start))
    if tracer:
        tracer.root(0, start, h0, omega * h0)                # drawn even when no partition exists
    if h0 == INF:
        return Result(name, [], INF, status="no_solution", seconds=time.perf_counter() - t0, extra=extra)

    g = {start: 0.0}
    parent: dict[int, tuple[int, int, int] | None] = {start: None}   # state -> (parent, G, node id)
    hval = {start: h0}
    node_of = {start: 0}
    nid_counter = count(1)
    seq = count()
    # heap entry: (f, |R|, random tie, seq, g, state, node id, parent node id, G, c(G), h, step)
    open_ = [(omega * h0, popcount(prob.R_of(start)), 0.0, next(seq), 0.0, start, 0, -1, 0, 0.0, h0, 0)]
    expanded = evaluated = added = 0

    def result(groups: list[int], cost: float, **kw) -> Result:
        return Result(name, groups, cost, expanded=expanded, successors_evaluated=evaluated,
                      added_to_frontier=added, seconds=time.perf_counter() - t0, extra=extra, **kw)

    while open_:
        f, _, _, _, gs, s, nid, pnid, G_in, c_in, h_in, gen_in = heapq.heappop(open_)
        if gs > g[s]:
            if tracer:
                tracer.drop(nid)
            continue                                         # stale entry (lazy deletion)
        if prob.R_of(s) == 0:
            groups, cur = [], s
            while parent[cur] is not None:
                ps, G, _ = parent[cur]
                groups.append(G)
                cur = ps
            groups.reverse()
            if tracer:
                tracer.goal(nid, _chain(prob, parent, node_of, g, hval, omega, s))
            return result(groups, prob.total_cost(groups), optimal=exact)
        if cfg.astar_expansions is not None and expanded >= cfg.astar_expansions:
            return result([], INF, status="budget")
        if deadline is not None and time.time() > deadline:
            return result([], INF, status="limit")
        if should_stop and should_stop():
            return result([], INF, status="stopped")

        k_left = prob.groups_left(s)
        R = prob.R_of(s)
        if vector:
            ranked, n_succ = _ranked_vector(prob, s, R, k_left, gs, omega, top_m, rng, cfg.pool)
        else:
            groups_c, costs_c, hs_c = scored_children(prob, s, cfg.pool)
            ranked = []
            for G, cG, h2 in zip(groups_c, costs_c, hs_c):
                s2 = prob.pack(R ^ G, k_left - 1)
                h2 = hh(s2, h2)
                if h2 == INF:
                    continue
                g2 = gs + cG
                f2 = g2 + omega * h2
                ranked.append((f2, rng.random() if rng else 0.0, G, cG, g2, h2, s2))
            n_succ = len(ranked)
            ranked.sort(key=lambda r: (r[0], r[1], r[2]))
            if top_m is not None:
                ranked = ranked[:top_m]                      # Top-M successors by f_ω
        evaluated += n_succ
        children = []
        for f2, tie, G, cG, g2, h2, s2 in ranked:
            if g2 < g.get(s2, INF):                          # better path -> (re)open s2
                cn = next(nid_counter)
                g[s2], parent[s2], node_of[s2], hval[s2] = g2, (s, G, nid), cn, h2
                added += 1
                heapq.heappush(open_, (f2, popcount(prob.R_of(s2)), tie, next(seq), g2, s2, cn, nid,
                                       G, cG, h2, expanded + 1))
                if tracer and not tracer.truncated:
                    children.append((cn, G, cG, g2, h2, f2, s2))
        if tracer:
            tracer.expand(nid, pnid, G_in, c_in, gs, h_in, f, s, expanded, gen_in, len(open_),
                          n_succ, children)
        expanded += 1

    return result([], INF, status="no_solution")


def _ranked_vector(prob: Problem, s: int, R: int, k_left: int, gs: float, omega: float, top_m: int | None,
                   rng: random.Random | None, pool: int | None) -> tuple[list[tuple], int]:
    """The ranking step of `astar` in numpy: successors with finite H, sorted by (f_ω, random tie,
    G) and cut to Top-M. Element-wise float64 arithmetic is the same IEEE operation as the scalar
    loop, the random ties are drawn in the same order, and lexsort orders by the same keys, so the
    result is identical (tests/test_search.py). Returns (ranked tuples, number of successors)."""
    table = prob.table()
    if prob.fixed_k and k_left <= 0:
        return [], 0
    a = anchor_of(prob, R)
    sel = table.children(R, a, k_left, pool_mask(prob, R, a, pool))
    sel = sel[np.argsort(table.mask[sel], kind="stable")]           # sorted by G
    hs = table.child_bounds(R, k_left, sel, prob.bound)
    keep = hs != INF
    sel, hs = sel[keep], hs[keep]
    n = len(sel)
    G, c = table.mask[sel], table.cost[sel]
    g2 = gs + c
    f2 = g2 + omega * hs
    tie = np.array([rng.random() for _ in range(n)]) if rng else np.zeros(n)
    order = np.lexsort((G, tie, f2))
    if top_m is not None:
        order = order[:top_m]                                       # Top-M successors by f_ω
    k2 = k_left - 1
    return [(f, t, Gi, ci, gi, hi, prob.pack(R ^ Gi, k2)) for f, t, Gi, ci, gi, hi in
            zip(f2[order].tolist(), tie[order].tolist(), G[order].tolist(), c[order].tolist(),
                g2[order].tolist(), hs[order].tolist())], n


def _chain(prob, parent, node_of, g, hval, omega, s) -> list[tuple]:
    """Nodes from the root to goal state s, for the A* tracer."""
    chain, cur = [], s
    while True:
        pr = parent[cur]
        chain.append((node_of[cur], node_of[pr[0]] if pr else -1, pr[1] if pr else 0,
                      prob.cost(pr[1]) if pr else 0.0, g[cur], hval[cur],
                      g[cur] + omega * hval[cur], cur))
        if pr is None:
            break
        cur = pr[0]
    chain.reverse()
    return chain

