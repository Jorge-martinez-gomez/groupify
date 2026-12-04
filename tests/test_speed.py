"""Speed-ups must not change results: the precomputed group table, the
vectorised heuristic, the cost prefix, the early break and the transposition table."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E402

import random
import unittest

from helpers import FIXED, SMALL, dfbb_reference

from groupify import config as cfg
from groupify.dfbb import dfbb
from groupify.problem import INF, Problem
from groupify.search import anchor_of
from groupify.synthetic import make_synthetic

PARAMS = (SMALL, FIXED, cfg.Params())


class TestGroupTable(unittest.TestCase):
    def test_all_valid_groups_and_identical_costs(self):
        from itertools import combinations
        for params in PARAMS:
            for seed in range(3):
                ds = make_synthetic(14, seed, p_slot=0.5)
                fast, ref = Problem(ds, params), Problem(ds, params, use_table=False)
                t = fast.table()
                brute = {sum(1 << i for i in comb) for k in range(params.A, params.B + 1)
                         for comb in combinations(range(ds.n), k)
                         if ref.is_valid_group(sum(1 << i for i in comb))}
                self.assertEqual(set(t.mask.tolist()), brute)
                for G, c in zip(t.mask.tolist(), t.cost.tolist()):
                    self.assertEqual(c, ref.cost(G))                     # bit-identical
                for k in range(t.count):                                 # stored under its anchor
                    a = anchor_of(ref, int(t.mask[k]))
                    self.assertTrue(t.start[a] <= k < t.end[a])

    def test_vectorised_bounds_are_bit_identical(self):
        rng = random.Random(3)
        for params in PARAMS:
            for bound in cfg.BOUNDS:
                for seed in range(3):
                    ds = make_synthetic(16, seed, p_slot=0.5)
                    fast, ref = Problem(ds, params, bound), Problem(ds, params, bound, use_table=False)
                    t = fast.table()
                    for _ in range(25):
                        R = sum(1 << i for i in range(ds.n) if rng.random() < 0.8) or 1
                        a = anchor_of(ref, R)
                        for gl in ([0] if not fast.fixed_k else [2, 3, 4]):
                            sel = t.children(R, a, gl)
                            hs = t.child_bounds(R, gl, sel, bound == "strong")
                            for k, hv in zip(sel.tolist(), hs.tolist()):
                                self.assertEqual(hv, ref.h(ref.pack(R ^ int(t.mask[k]), gl - 1)))

    def test_cost_prefix_returns_exactly_the_cheap_children(self):
        rng = random.Random(5)
        ds = make_synthetic(16, 1, p_slot=0.5)
        prob = Problem(ds, cfg.Params(A=3, B=4))
        t = prob.table()
        for _ in range(50):
            R = sum(1 << i for i in range(ds.n) if rng.random() < 0.85) or 1
            a = anchor_of(prob, R)
            g, ub = rng.uniform(0, 5), rng.uniform(3, 12)
            all_ = t.children(R, a)
            want = sorted(k for k in all_.tolist() if g + t.cost[k] < ub)
            self.assertEqual(sorted(t.children(R, a, g=g, ub=ub).tolist()), want)


class TestIdenticalOptimum(unittest.TestCase):
    def test_dfbb_equals_literal_reference(self):
        """Optimised DFS-BB vs the plain reference DFS-BB (several seeds, free and fixed K)."""
        for params in (SMALL, FIXED):
            for bound in cfg.BOUNDS:
                for seed in range(6):
                    ds = make_synthetic(13, seed, p_slot=0.5)
                    ref, _ = dfbb_reference(Problem(ds, params, bound, use_table=False))
                    for transposition in (True, False):
                        res = dfbb(Problem(ds, params, bound),
                                   cfg.SearchConfig(bb_time=None, transposition=transposition))
                        if ref == INF:
                            self.assertEqual(res.status, "no_solution")
                        else:
                            self.assertTrue(res.optimal)
                            self.assertEqual(res.cost, ref, f"seed={seed} bound={bound}")

    def test_spec_and_strong_bounds_reach_the_same_optimum(self):
        for seed in range(4):
            ds = make_synthetic(16, seed, p_slot=0.55)
            a = dfbb(Problem(ds, SMALL, "counting"), cfg.SearchConfig(bb_time=None))
            b = dfbb(Problem(ds, SMALL, "strong"), cfg.SearchConfig(bb_time=None))
            self.assertTrue(a.optimal and b.optimal)
            self.assertAlmostEqual(a.cost, b.cost, places=12)


if __name__ == "__main__":
    unittest.main()
