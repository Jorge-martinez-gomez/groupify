"""Groupify command line.

    python -m groupify                                    # pipeline on data/Survey_1.csv
    python -m groupify --bb-time 0                        # restricted A* + hill climbing (no DFS-BB)
    python -m groupify --synthetic 12 --A 3 --B 4 --method astar    # exact A* (small N only)
    python -m groupify --workers 1                        # sequential (same restricted-A* and hill-climbing result)

Options in the group "optional" are off by default.
The web frontend is started with:  python -m groupify.server
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

from . import config as cfg
from . import data, evaluate
from .parallel import default_workers
from .pipeline import STATUS_TEXT, check, run_method
from .problem import Problem
from .synthetic import make_synthetic

DEFAULT_CSV = os.path.join("data", "Survey_1.csv")


def _none_or(cast):
    """argparse type: 'none' -> None, else cast(value)."""
    return lambda v: None if v.lower() == "none" else cast(v)


def build_parser() -> argparse.ArgumentParser:
    """Command-line options (named after the symbols A, B, α, τ, ρ, ω, M, R_HC, I_max)."""
    P, S = cfg.Params(), cfg.SearchConfig()
    a = argparse.ArgumentParser(prog="python -m groupify", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    io = a.add_argument_group("input / output")
    io.add_argument("--csv", default=DEFAULT_CSV, help="survey CSV (default: %(default)s)")
    io.add_argument("--synthetic", type=int, metavar="N", help="use a random synthetic cohort of N students")
    io.add_argument("--method", default="pipeline", choices=["pipeline", "restricted", "hill", "astar", "dfbb"],
                    help="pipeline: restricted A* -> hill climbing -> DFS-BB (default) | restricted A* only | "
                         "hill: restricted A* + hill climbing | "
                         "astar (exact A*, small N) | dfbb (DFS-BB from scratch)")
    io.add_argument("--out", default="out", help="output folder (default: %(default)s)")
    io.add_argument("--seed", type=int, default=S.seed, help="seed of the synthetic data and of the tie-breaking")

    pr = a.add_argument_group("problem")
    pr.add_argument("--A", type=int, default=P.A, help="minimum group size A (default %(default)s)")
    pr.add_argument("--B", type=int, default=P.B, help="maximum group size B (default %(default)s)")
    pr.add_argument("--alpha", type=int, default=P.alpha, help="α: minimum common slots (default %(default)s)")
    pr.add_argument("--tau", type=int, default=P.tau, help="τ: preferred common slots (default %(default)s)")
    pr.add_argument("--rho", type=int, default=P.rho, help="ρ: target speaking rating (default %(default)s)")
    pr.add_argument("--m", type=int, default=P.m, help="m: technical students wanted per group (default %(default)s)")
    for t in cfg.TERMS:
        pr.add_argument(f"--w-{t}", type=float, default=getattr(P, f"w_{t}"), metavar="W",
                        help=f"weight w_{t} (default %(default)s)")

    se = a.add_argument_group("search")
    se.add_argument("--omega", type=float, default=S.omega, help="ω > 1 of restricted A* (default %(default)s)")
    se.add_argument("--top-m", type=_none_or(int), default=S.top_m, help="M: successors kept (default %(default)s)")
    se.add_argument("--astar-expansions", type=_none_or(int), default=S.astar_expansions,
                    help="expansion budget of each restricted-A* run; a run that reaches it is skipped. "
                         "The result is then the same on every computer; 'none' = no budget (default %(default)s)")
    se.add_argument("--safety-time", type=_none_or(float), default=S.safety_time,
                    help="safety time limit in seconds for all restricted-A* runs together (exact A*: its run); "
                         "not meant to be reached, reported if it is; 'none' = no limit (default %(default)s)")
    se.add_argument("--r-hc", type=int, default=S.r_hc, help="R_HC: hill-climbing starts (default %(default)s)")
    se.add_argument("--i-max", type=int, default=S.i_max, help="I_max: swaps per run (default %(default)s)")
    se.add_argument("--bb-time", type=_none_or(float), default=S.bb_time,
                    help="DFS-BB time limit in seconds; 'none' = run to completion (default %(default)s)")
    se.add_argument("--workers", type=int, default=default_workers(),
                    help="processes for the R_HC runs and DFS-BB (default: os.cpu_count() = %(default)s)")
    se.add_argument("--anchor", default=P.anchor, choices=list(cfg.ANCHORS),
                    help="anchor rule: 'rarity' = fewest free slots, then rarer profile; 'peers' = fewest "
                         "compatible peers (default %(default)s)")
    se.add_argument("--bound", default=S.bound, choices=list(cfg.BOUNDS),
                    help="heuristic of DFS-BB: 'H' = max(H_count, S); 'counting' = the five counting terms "
                         "only, experimental (default %(default)s)")
    se.add_argument("--astar-bound", default=S.astar_bound, choices=list(cfg.BOUNDS),
                    help="heuristic inside f_ω of restricted A*: 'H' = max(H_count, S); 'counting' = the five "
                         "counting terms only, experimental: it finds no partition on the survey (default %(default)s)")

    ex = a.add_argument_group("optional (off by default)")
    ex.add_argument("--K", type=int, default=None, help="fix the number of groups")
    ex.add_argument("--guide", type=_none_or(str), default=S.guide,
                    help="add guide·k_low to H in A* ('auto' or a number; not admissible)")
    ex.add_argument("--pool", type=_none_or(int), default=S.pool,
                    help="candidate students per group in A* (loses optimality)")
    ex.add_argument("--hc-moves", action="store_true", help="hill climbing also moves single students")
    ex.add_argument("--hc-kicks", type=int, default=S.hc_kicks, help="random-kick restarts after hill climbing")
    ex.add_argument("--no-transposition", action="store_true",
                    help="disable the DFS-BB transposition table (plain O(b·d) memory; same result)")
    return a


def configs(args: argparse.Namespace) -> tuple[cfg.Params, cfg.SearchConfig]:
    """Params and SearchConfig from parsed arguments."""
    weights = {f"w_{t}": getattr(args, f"w_{t}") for t in cfg.TERMS}
    params = cfg.Params(A=args.A, B=args.B, alpha=args.alpha, tau=args.tau, rho=args.rho, m=args.m,
                        K=args.K, anchor=args.anchor, **weights)
    guide = args.guide if args.guide in (None, "auto") else float(args.guide)
    sc = cfg.SearchConfig(omega=args.omega, top_m=args.top_m, astar_expansions=args.astar_expansions,
                          safety_time=args.safety_time,
                          astar_bound=args.astar_bound, r_hc=args.r_hc, i_max=args.i_max,
                          bb_time=args.bb_time, bound=args.bound, transposition=not args.no_transposition,
                          workers=max(1, args.workers), seed=args.seed, guide=guide, pool=args.pool,
                          hc_moves=args.hc_moves, hc_kicks=args.hc_kicks)
    return params, sc


def main(argv: list[str] | None = None) -> None:
    """Run the chosen method and write out/assignment.csv and out/dashboard.png."""
    for stream in (sys.stdout, sys.stderr):              # never crash on a non-UTF-8 console
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    ap = build_parser()
    args = ap.parse_args(argv)
    warnings.simplefilter("always")
    try:                                   # invalid settings or input: one line, no traceback
        params, sc = configs(args)
        if args.synthetic:
            ds = make_synthetic(args.synthetic, args.seed)
        elif os.path.exists(args.csv):
            ds = data.load_survey(args.csv, params.alpha, params.anchor, params.rho)
        else:
            raise SystemExit(f"survey not found: {args.csv} (use --csv FILE or --synthetic N)")
        prob = Problem(ds, params, sc.bound)
        check(prob, args.method, sc)
    except ValueError as e:
        ap.exit(2, f"{ap.prog}: error: {e}\n")
    print(data.describe(prob.ds), "\n")
    res, _ = run_method(prob, args.method, sc)
    if not res.groups:
        raise SystemExit(f"{res.method}: {STATUS_TEXT.get(res.status, res.status)} (no assignment found)")
    print("\n" + evaluate.report(prob, res.groups, f"{res.method} ({res.seconds:.1f}s)"))

    base = evaluate.random_baseline(prob, evaluate.BASELINE_DRAWS, args.seed)
    print(f"\nrandom assignment: mean cost {base['mean_cost']:.2f} ± {base['stdev_cost']:.2f}, "
          f"best of {base['trials']}: {base['best_cost']:.2f}, "
          f"{base['share_groups_that_cannot_meet']:.0%} of groups share no free slot")
    os.makedirs(args.out, exist_ok=True)
    evaluate.export_csv(prob, res.groups, os.path.join(args.out, "assignment.csv"))
    evaluate.plot_dashboard(prob, res.groups, base, os.path.join(args.out, "dashboard.png"))
    print(f"\nwritten to {args.out}/ (assignment.csv, dashboard.png)")


if __name__ == "__main__":
    main()
