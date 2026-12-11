"""Parallelism (multiprocessing, spawn): N workers give the same results as one worker."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E402

import unittest
from dataclasses import replace

from helpers import FIXED, SMALL

from groupify import config as cfg
from groupify.dfbb import dfbb
from groupify.groups import GroupTable
from groupify.parallel import SearchPool, context, parallel_dfbb
from groupify.pipeline import run_pipeline
from groupify.problem import Problem
from groupify.synthetic import make_synthetic


class TestParallel(unittest.TestCase):
    def test_spawn_start_method(self):
        self.assertEqual(context().get_start_method(), "spawn")

    def test_dfbb_same_optimum_with_one_and_n_workers(self):
        for params in (SMALL, FIXED):
            for seed in range(3):
                prob = Problem(make_synthetic(15, seed, p_slot=0.5), params)
                one = dfbb(prob, cfg.SearchConfig(bb_time=None, workers=1))
                with SearchPool(prob, 3) as sp:
                    many = parallel_dfbb(prob, cfg.SearchConfig(bb_time=None, workers=3), sp=sp)
                self.assertEqual(one.status, many.status)
                if one.groups:
                    self.assertTrue(one.optimal and many.optimal)
                    self.assertAlmostEqual(one.cost, many.cost, places=12)

    def test_dfbb_parallel_from_incumbent(self):
        prob = Problem(make_synthetic(18, 4, p_slot=0.55), cfg.Params(A=3, B=4))
        sc = cfg.SearchConfig(r_hc=2, bb_time=0.0, workers=1)
        hc, _ = run_pipeline(prob, sc, log=lambda *_: None)
        one = dfbb(prob, cfg.SearchConfig(bb_time=None, workers=1), incumbent=hc.groups)
        many = dfbb(prob, cfg.SearchConfig(bb_time=None, workers=4), incumbent=hc.groups)
        self.assertTrue(one.optimal and many.optimal)
        self.assertAlmostEqual(one.cost, many.cost, places=12)

    def test_rhc_runs_identical_with_one_and_n_workers(self):
        # the runs are limited by expansions, not by time, so the result never depends on the clock
        prob = Problem(make_synthetic(20, 2, p_slot=0.55), cfg.Params(A=3, B=4))
        sc = cfg.SearchConfig(r_hc=8, bb_time=0.0, workers=1)
        _, s1 = run_pipeline(prob, sc, log=lambda *_: None)
        _, s4 = run_pipeline(prob, replace(sc, workers=3), log=lambda *_: None)
        key = lambda st: [(r["run"], r["omega"], r["astar_status"], r["astar_cost"], r["astar_expanded"],  # noqa: E731
                           r["hill_cost"]) for r in st["runs"]]
        self.assertEqual([r["run"] for r in s1["runs"]], list(range(8)))
        self.assertEqual(key(s1), key(s4))
        self.assertEqual(s1["hill"].cost, s4["hill"].cost)
        self.assertEqual(s1["hill"].groups, s4["hill"].groups)

    def test_tracing_every_run_changes_nothing_and_keeps_the_best_run(self):
        prob = Problem(make_synthetic(16, 4, p_slot=0.55), cfg.Params(A=3, B=4))
        sc = cfg.SearchConfig(r_hc=6, bb_time=0.0, workers=1)
        key = lambda st: [(r["run"], r["omega"], r["astar_cost"], r["astar_expanded"], r["hill_cost"],  # noqa: E731
                           r["hill_iterations"]) for r in st["runs"]]
        _, plain = run_pipeline(prob, sc, log=lambda *_: None)
        for workers in (1, 3):
            _, st = run_pipeline(prob, replace(sc, workers=workers), log=lambda *_: None, trace=True)
            self.assertEqual(key(st), key(plain))
            self.assertEqual(st["hill"].groups, plain["hill"].groups)
            best = st["hill"].extra["best_run"]
            run = next(r for r in st["runs"] if r["run"] == best)
            self.assertEqual(st["astar"].extra["omega"], run["omega"])
            self.assertEqual(st["astar"].cost, run["astar_cost"])
            self.assertEqual(st["hill"].extra["trace"], run["hill_trace"])
            ev = run["hill_trace"]["events"]
            self.assertEqual((ev[0]["type"], ev[0]["restart"]), ("start", best))
            self.assertAlmostEqual(ev[-1]["total"], st["hill"].cost, places=3)
            self.assertTrue(all(r["astar_trace"]["expansions"] for r in st["runs"]))

    def test_depth_counters_of_parallel_dfbb_add_up(self):
        # the counters by depth cover the whole run (split levels and every subtree) and the
        # totals shown on the page are their sums, in both versions
        prob = Problem(make_synthetic(16, 3), cfg.Params())
        res, _ = run_pipeline(prob, cfg.SearchConfig(bb_time=0.0, workers=1), log=lambda *_: None)
        seq = dfbb(prob, cfg.SearchConfig(bb_time=None, workers=1), incumbent=res.groups)
        par = dfbb(prob, cfg.SearchConfig(bb_time=None, workers=3), incumbent=res.groups)
        self.assertEqual(seq.cost, par.cost)
        for r in (seq, par):
            rows = r.extra["by_depth"]
            self.assertEqual(rows[0]["expanded"], 1)                       # the root
            self.assertEqual(sum(x["expanded"] for x in rows), r.expanded)
            for key, total in (("pruned_bound", "pruned_bound"), ("cut", "cut_by_break"), ("pruned_seen", "pruned_seen"),
                               ("goals", "goals")):
                self.assertEqual(sum(x[key] for x in rows), r.extra[total], key)
            self.assertEqual(r.extra["visits"], sum(x["expanded"] + x["pruned_bound"] + x["pruned_seen"] + x["goals"]
                                                    for x in rows))
            # the page's four counters ("pruned by the bound" includes the cut siblings) add up to
            # the visited nodes plus the siblings cut by the early break, which are never visited
            self.assertEqual(r.expanded + r.extra["pruned_bound"] + r.extra["cut_by_break"] + r.extra["pruned_seen"]
                             + r.extra["goals"], r.extra["visits"] + r.extra["cut_by_break"])
            self.assertTrue(all(any(v for k, v in x.items() if k != "depth") for x in rows))   # no empty rows

    def test_live_progress_counts_every_finished_run(self):
        # with workers the main process runs one start itself while a thread collects the others:
        # the progress counts each finished run once, in order, and the result is unchanged
        prob = Problem(make_synthetic(16, 4, p_slot=0.55), cfg.Params(A=3, B=4))
        sc = cfg.SearchConfig(r_hc=4, bb_time=0.0, workers=3)
        seen = []
        res, st = run_pipeline(prob, sc, log=lambda *_: None,
                               progress=lambda d: seen.append(d["runs_done"]) if "runs_done" in d else None)
        self.assertEqual(seen, [0, 1, 2, 3, 4])
        _, one = run_pipeline(prob, replace(sc, workers=1), log=lambda *_: None)
        self.assertEqual(res.cost, one["hill"].cost)

    def test_runs_that_reach_the_expansion_budget_are_skipped_and_reported(self):
        prob = Problem(make_synthetic(16, 3, p_slot=0.55), cfg.Params(A=3, B=4))
        for workers in (1, 3):
            sc = cfg.SearchConfig(r_hc=3, bb_time=0.0, workers=workers, astar_expansions=2)
            res, st = run_pipeline(prob, sc, log=lambda *_: None)
            self.assertEqual([r["astar_status"] for r in st["runs"]], ["budget"] * 3)
            self.assertEqual([r["astar_expanded"] for r in st["runs"]], [2] * 3)
            self.assertEqual([r["hill_iterations"] for r in st["runs"]], [0] * 3)
            self.assertNotIn("hill", st)
            self.assertEqual(res.groups, [])
            self.assertEqual(len(st["notes"]), 1)
            self.assertIn("expansion budget of 2", st["notes"][0])

    def test_runs_cut_by_the_safety_time_limit_are_skipped_and_reported(self):
        prob = Problem(make_synthetic(16, 3, p_slot=0.55), cfg.Params(A=3, B=4))
        for workers in (1, 3):
            sc = cfg.SearchConfig(r_hc=3, bb_time=0.0, workers=workers, safety_time=-1.0)  # deadline already past
            res, st = run_pipeline(prob, sc, log=lambda *_: None)
            self.assertEqual([r["astar_status"] for r in st["runs"]], ["limit"] * 3)
            self.assertEqual([r["hill_iterations"] for r in st["runs"]], [0] * 3)
            self.assertNotIn("hill", st)
            self.assertEqual(res.groups, [])
            self.assertEqual(len(st["notes"]), 1)
            self.assertIn("safety time limit", st["notes"][0])
            self.assertIn("may differ on another computer", st["notes"][0])

    def test_parallel_group_enumeration_is_identical(self):
        prob = Problem(make_synthetic(26, 1, p_slot=0.5), cfg.Params())
        a, b = GroupTable(prob, 1), GroupTable(prob, 3)
        self.assertEqual(a.mask.tolist(), b.mask.tolist())
        self.assertEqual(a.cost.tolist(), b.cost.tolist())


if __name__ == "__main__":
    unittest.main()
