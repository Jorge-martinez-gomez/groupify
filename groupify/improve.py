"""Hill climbing.

Neighbourhood 𝒩(𝒫): swap one student of one group with one student of another group. Sizes are
preserved, so only the shared availability (>= α common slots) of the two modified groups is
re-checked, and only those two groups are re-scored.  Best improvement: apply the feasible swap
with the most negative ΔC; repeat until no swap has ΔC < 0 or I_max swaps were applied.

Optional (off by default):
  * moves  - also move one student to another group when sizes allow (changes the size pattern);
  * kicks  - after the descent, restart from random perturbations of the best partition.
The R_HC distinct starting partitions are produced by the pipeline (restricted A* with different
ω and seeded tie-breaking); see pipeline.py.
"""
from __future__ import annotations

import random
import time
from typing import TYPE_CHECKING, Callable, Iterator

from .bits import members
from .config import SearchConfig
from .problem import Problem
from .search import Result

if TYPE_CHECKING:
    from .tracing import HillClimbTrace

#: ΔC must be below -EPS to count as an improvement (guards against floating-point noise).
EPS = 1e-9


def neighbours(prob: Problem, groups: list[int], moves: bool = False) -> Iterator[tuple[float, int, int, int, int]]:
    """Yield (ΔC, i, j, new G_i, new G_j) for every feasible swap (and move, optional)."""
    A, B = prob.p.A, prob.p.B
    vc = prob.valid_cost
    for i in range(len(groups)):
        Gi = groups[i]
        ci = prob.cost(Gi)
        mi = members(Gi)
        for j in range(i + 1, len(groups)):
            Gj = groups[j]
            base = ci + prob.cost(Gj)
            mj = members(Gj)
            for a in mi:                                       # swaps
                Gi_a = Gi ^ (1 << a)
                Gj_a = Gj | (1 << a)
                for b in mj:
                    ci2 = vc(Gi_a | (1 << b))
                    if ci2 is None:
                        continue
                    cj2 = vc(Gj_a ^ (1 << b))
                    if cj2 is None:
                        continue
                    yield ci2 + cj2 - base, i, j, Gi_a | (1 << b), Gj_a ^ (1 << b)
            if not moves:
                continue
            if len(mi) > A and len(mj) < B:                    # optional: move i -> j
                for a in mi:
                    Ni, Nj = Gi ^ 1 << a, Gj | 1 << a
                    c1, c2 = vc(Ni), vc(Nj)
                    if c1 is not None and c2 is not None:
                        yield c1 + c2 - base, i, j, Ni, Nj
            if len(mj) > A and len(mi) < B:                    # optional: move j -> i
                for b in mj:
                    Ni, Nj = Gi | 1 << b, Gj ^ 1 << b
                    c1, c2 = vc(Ni), vc(Nj)
                    if c1 is not None and c2 is not None:
                        yield c1 + c2 - base, i, j, Ni, Nj


def descend(prob: Problem, groups: list[int], i_max: int, moves: bool = False, tracer: HillClimbTrace | None = None,
            run: int = 0, should_stop: Callable[[], bool] | None = None) -> tuple[list[int], int]:
    """Best-improvement descent. Returns (local optimum, number of applied swaps).

    Ties between equally good swaps go to the first one in enumeration order (deterministic)."""
    groups = list(groups)
    it = 0
    while it < i_max:
        if should_stop and should_stop():
            break
        best = None
        feasible = improving = 0
        for mv in neighbours(prob, groups, moves):
            feasible += 1
            if mv[0] < -EPS:
                improving += 1
            if best is None or mv[0] < best[0]:
                best = mv
        if best is None or best[0] >= -EPS:
            if tracer:
                tracer.info = {"feasible": feasible, "improving": 0, "reason": "local optimum"}
            return groups, it                                  # local optimum
        delta, i, j, Ni, Nj = best
        before = list(groups)
        groups[i], groups[j] = Ni, Nj
        it += 1
        if tracer:
            tracer.move("move", run, before, i, j, Ni, Nj, delta, prob.total_cost(groups), groups,
                        {"feasible": feasible, "improving": improving})
    if tracer:
        tracer.info = {"reason": "I_max reached"}
    return groups, it


def perturb(prob: Problem, groups: list[int], rng: random.Random, kicks: int = 3,
            tracer: HillClimbTrace | None = None, run: int = 0) -> list[int]:
    """Optional: apply `kicks` random feasible swaps/moves (used by the kick restarts)."""
    groups = list(groups)
    for _ in range(kicks):
        legal = list(neighbours(prob, groups, moves=True))
        if not legal:
            break
        delta, i, j, Ni, Nj = rng.choice(legal)
        before = list(groups)
        groups[i], groups[j] = Ni, Nj
        if tracer:
            tracer.move("kick", run, before, i, j, Ni, Nj, delta, prob.total_cost(groups), groups)
    return groups


def hill_climb(prob: Problem, groups: list[int], cfg: SearchConfig = SearchConfig(), tracer: HillClimbTrace | None = None,
               run: int = 0, should_stop: Callable[[], bool] | None = None) -> Result:
    """Hill climbing from one starting partition (one of the R_HC runs).

    cfg.i_max bounds the number of applied swaps. Optional: cfg.hc_moves, cfg.hc_kicks.
    """
    t0 = time.perf_counter()
    start_cost = prob.total_cost(groups)
    if tracer:
        tracer.start(groups, start_cost, run)
    best, iters = descend(prob, groups, cfg.i_max, cfg.hc_moves, tracer, run, should_stop)
    best_cost = prob.total_cost(best)
    if tracer:
        tracer.restart_end(run, best_cost, True, best_cost)
    kicks_done = 0
    if cfg.hc_kicks:                                           # optional: kick restarts
        rng = random.Random(cfg.seed + run)
        for k in range(1, cfg.hc_kicks + 1):
            if should_stop and should_stop():
                break
            if tracer:
                tracer.reset(best, best_cost, run, k)
            cand, n = descend(prob, perturb(prob, best, rng, 3, tracer, run), cfg.i_max, cfg.hc_moves,
                              tracer, run, should_stop)
            iters += n
            c = prob.total_cost(cand)
            accepted = c < best_cost - EPS
            if accepted:
                best, best_cost = cand, c
            kicks_done += 1
            if tracer:
                tracer.restart_end(run, c, accepted, best_cost, k)
    return Result("Hill climbing", best, best_cost, expanded=iters, seconds=time.perf_counter() - t0,
                  extra={"start_cost": start_cost, "iterations": iters, "kicks": kicks_done,
                         "local_optimum": iters < cfg.i_max})
