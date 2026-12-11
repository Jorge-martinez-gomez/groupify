"""Speed-ups must not change results: the precomputed group table, the
vectorised heuristic, the incremental S and S_IP with the S test of DFS-BB, the cost prefix,
the early break and the transposition table."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E402

import random
import unittest
from unittest import mock

from helpers import FIXED, SMALL, dfbb_reference

from groupify import config as cfg
from groupify.dfbb import BranchAndBound, dfbb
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
                            hs = t.child_bounds(R, gl, sel, bound)
                            for k, hv in zip(sel.tolist(), hs.tolist()):
                                self.assertEqual(hv, ref.h(ref.pack(R ^ int(t.mask[k]), gl - 1)))

    def test_fast_H_equals_the_plain_H_on_random_states(self):
        """Fast H (S and S_IP passed down a random path, S(R\\G) = S(R) − Σ_{i∈G} share_i, every child
        vectorised) against the plain H (direct sums over R, no group table), bit for bit."""
        rng = random.Random(11)
        for params in PARAMS:
            for seed in range(4):
                ds = make_synthetic(16, seed, p_slot=0.5)
                fast, plain = Problem(ds, params, "H"), Problem(ds, params, "H", use_table=False)
                t = fast.table()
                share, share_IP = plain.shares()
                for _ in range(15):                        # random walks from the root
                    s = fast.start_state()
                    sums = t.share_sums(fast.R_of(s))
                    while fast.R_of(s):
                        R, gl = fast.R_of(s), fast.groups_left(s)
                        self.assertEqual(sums, (sum(share[i] for i in range(ds.n) if R >> i & 1),
                                                sum(share_IP[i] for i in range(ds.n) if R >> i & 1)))
                        sel = t.children(R, anchor_of(fast, R), gl)
                        if len(sel) == 0:
                            break
                        hs = t.child_bounds(R, gl, sel, "H", sums)
                        for k, hv in zip(sel.tolist(), hs.tolist()):
                            self.assertEqual(hv, plain.h(plain.pack(R ^ int(t.mask[k]), gl - 1)))
                        S, S_IP = t.shares_after(sel, sums)
                        j = rng.randrange(len(sel))
                        s = fast.pack(R ^ int(t.mask[sel[j]]), gl - 1)
                        sums = (float(S[j]), float(S_IP[j]))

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

    def test_S_test_changes_neither_the_search_nor_the_counters(self):
        """DFS-BB with H drops the children that already fail with S before scoring them; without
        that test every child is scored. Same partition, cost, proof, nodes and counters by depth."""
        def run(prob, on):
            with mock.patch.object(BranchAndBound, "share_filter", on):
                r = dfbb(prob, cfg.SearchConfig(bb_time=None, workers=1))
            e = r.extra
            return (r.cost, r.optimal, sorted(r.groups), r.expanded, e["by_depth"],
                    [e[k] for k in ("pruned_bound", "cut_by_break", "pruned_seen", "goals", "visits")])
        for params in (SMALL, FIXED, cfg.Params()):
            for seed in range(4):
                ds = make_synthetic(18, seed, p_slot=0.55)
                with_test, without = run(Problem(ds, params, "H"), True), run(Problem(ds, params, "H"), False)
                self.assertEqual(with_test, without, f"seed={seed}")

    def test_H_and_counting_terms_only_reach_the_same_optimum(self):
        for seed in range(4):
            ds = make_synthetic(16, seed, p_slot=0.55)
            a = dfbb(Problem(ds, SMALL, "counting"), cfg.SearchConfig(bb_time=None))
            b = dfbb(Problem(ds, SMALL, "H"), cfg.SearchConfig(bb_time=None))
            self.assertTrue(a.optimal and b.optimal)
            self.assertAlmostEqual(a.cost, b.cost, places=12)


if __name__ == "__main__":
    unittest.main()
