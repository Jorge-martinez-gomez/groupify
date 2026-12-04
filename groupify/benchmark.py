"""Benchmarks of DFS-BB and of the parallel R_HC runs (aggregate numbers only, no personal data).

    python -m groupify.benchmark                       # everything below, on data/Survey_1.csv
    python -m groupify.benchmark --part subsets        # time to prove the optimum, N = 16/20/24
    python -m groupify.benchmark --part full           # full survey with a fixed time limit
    python -m groupify.benchmark --part rhc            # R_HC runs with 1 and N workers

Subsets are random survey subsets (seeded). Every DFS-BB run starts from the same incumbent:
the result of restricted A* + hill climbing on that subset.
"""
from __future__ import annotations

import argparse
import random
import time
import warnings
from dataclasses import replace

from . import config as cfg
from . import data
from .dfbb import dfbb
from .parallel import default_workers
from .pipeline import run_pipeline
from .problem import Problem

REFERENCE_OPTIMUM = 20.048        # computed outside Groupify (ILP over all valid groups), check only


def _incumbent(prob: Problem, workers: int) -> list[int]:
    res, _ = run_pipeline(prob, cfg.SearchConfig(bb_time=0.0, workers=workers), log=lambda *_: None)
    return res.groups


def subsets(ds: data.Dataset, sizes: list[int], seeds: int, cap: float, workers: int) -> None:
    """Time to prove the optimum on random subsets, counting and strong bound, 1 and N workers."""
    print(f"\n## Time to prove the optimum (random survey subsets, cap {cap:.0f} s)\n")
    print("| N | seed | UB start | optimum | counting, 1 worker | strong, 1 worker | counting, %d workers |" % workers)
    print("|---|---|---|---|---|---|---|")
    for n in sizes:
        for seed in range(seeds):
            sub = ds.subset(sorted(random.Random(1000 * n + seed).sample(range(ds.n), n)))
            base = Problem(sub, cfg.Params())
            inc = _incumbent(base, 1)
            cells, best = [], None
            for bound, w in (("counting", 1), ("strong", 1), ("counting", workers)):
                prob = Problem(sub, cfg.Params(), bound)
                t0 = time.perf_counter()
                r = dfbb(prob, cfg.SearchConfig(bb_time=cap, bound=bound, workers=w), incumbent=inc)
                dt = time.perf_counter() - t0
                cells.append(f"{dt:.2f} s" + ("" if r.optimal else " (limit)"))
                best = r.cost if best is None else min(best, r.cost)
            print(f"| {n} | {seed} | {base.total_cost(inc):.3f} | {best:.3f} | " + " | ".join(cells) + " |",
                  flush=True)


def full(ds: data.Dataset, seconds: float, workers: int) -> None:
    """Full survey with a fixed time limit: best cost, reference optimum reached, proven."""
    print(f"\n## Full survey, DFS-BB with a {seconds:.0f} s limit\n")
    print("| bound | workers | UB start | best cost | reaches 20.048 | proven optimal | expanded nodes/s |")
    print("|---|---|---|---|---|---|---|")
    inc = _incumbent(Problem(ds, cfg.Params()), workers)
    for bound in cfg.BOUNDS:
        for w in (1, workers):
            prob = Problem(ds, cfg.Params(), bound)
            r = dfbb(prob, cfg.SearchConfig(bb_time=seconds, bound=bound, workers=w), incumbent=inc)
            rate = r.expanded / max(r.seconds, 1e-9)
            print(f"| {bound} | {w} | {prob.total_cost(inc):.3f} | {r.cost:.3f} | "
                  f"{'yes' if r.cost <= REFERENCE_OPTIMUM + 1e-3 else 'no'} | {'yes' if r.optimal else 'no'} | "
                  f"{rate:,.0f} |", flush=True)


def rhc(ds: data.Dataset, workers: int) -> None:
    """Restricted A* + hill climbing (R_HC runs sharing one time budget) with 1 and N workers."""
    print("\n## Restricted A* + hill climbing (R_HC runs)\n")
    print("| workers | time | runs with a partition | best start | best hill-climbing cost | groups |")
    print("|---|---|---|---|---|---|")
    for w in (1, workers):
        prob = Problem(ds, cfg.Params())
        t0 = time.perf_counter()
        res, st = run_pipeline(prob, replace(cfg.SearchConfig(), bb_time=0.0, workers=w), log=lambda *_: None)
        ok = [r for r in st["runs"] if r["astar_status"] == "ok"]
        print(f"| {w} | {time.perf_counter() - t0:.2f} s | {len(ok)}/{len(st['runs'])} | "
              f"{min(r['astar_cost'] for r in ok):.3f} | {res.cost:.3f} | {len(res.groups)} |", flush=True)


def main(argv: list[str] | None = None) -> None:
    """Run the selected benchmark parts and print Markdown tables."""
    a = argparse.ArgumentParser(prog="python -m groupify.benchmark", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--csv", default="data/Survey_1.csv")
    a.add_argument("--part", choices=["all", "subsets", "full", "rhc"], default="all")
    a.add_argument("--sizes", type=int, nargs="+", default=[16, 20, 24])
    a.add_argument("--seeds", type=int, default=3)
    a.add_argument("--cap", type=float, default=600.0, help="time cap per subset proof (s)")
    a.add_argument("--full-time", type=float, default=60.0, help="DFS-BB limit on the full survey (s)")
    a.add_argument("--workers", type=int, default=default_workers())
    args = a.parse_args(argv)
    warnings.simplefilter("ignore")
    ds = data.load_survey(args.csv)
    if args.part in ("all", "rhc"):
        rhc(ds, args.workers)
    if args.part in ("all", "subsets"):
        subsets(ds, args.sizes, args.seeds, args.cap, args.workers)
    if args.part in ("all", "full"):
        full(ds, args.full_time, args.workers)


if __name__ == "__main__":
    main()
