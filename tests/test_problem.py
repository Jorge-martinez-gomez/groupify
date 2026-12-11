"""The problem: defaults, cost terms, heuristic terms, admissibility, anchor rule."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E402

import random
import unittest
from dataclasses import fields

from helpers import FIXED, SMALL, brute_force, dataset, student

from groupify import config as cfg
from groupify.bits import mask_of, popcount
from groupify.problem import INF, Problem
from groupify.synthetic import make_synthetic


class TestDefaults(unittest.TestCase):
    def test_params_defaults(self):
        p = cfg.Params()
        self.assertEqual((p.A, p.B, p.alpha, p.tau, p.rho, p.m), (4, 5, 1, 4, 4, 1))
        self.assertEqual(p.weights, {"technical": 2, "speaking": 2, "leadership": 2, "background": 1,
                                     "interest": 0.5, "personality": 1, "availability": 3})
        self.assertEqual(sum(p.weights.values()), 11.5)        # max cost of one group
        self.assertIsNone(p.K)                                  # number of groups is free
        self.assertEqual(p.anchor, "rarity")                   # fewest free slots, then rarer profile

    def test_search_defaults(self):
        s = cfg.SearchConfig()
        self.assertGreater(s.omega, 1.0)                        # ω > 1
        self.assertEqual(s.top_m, 30)                           # M = 30
        self.assertEqual(s.bound, "H")                          # DFS-BB: H = max(H_count, S)
        self.assertEqual(s.astar_bound, "H")                    # restricted A*: the same H
        self.assertEqual(s.astar_expansions, 150_000)           # budget per run, not seconds
        self.assertEqual(s.safety_time, 600.0)
        # every optional setting is off by default
        self.assertIsNone(s.guide)
        self.assertIsNone(s.pool)
        self.assertFalse(s.hc_moves)
        self.assertEqual(s.hc_kicks, 0)

    def test_problem_defaults(self):
        prob = Problem(make_synthetic(10, 0), cfg.Params())
        self.assertEqual(prob.bound, "H")

    def test_invalid_parameters_are_rejected(self):
        for bad in ({"tau": 1}, {"rho": 1}, {"m": 0}, {"A": 6}, {"A": 1}, {"anchor": "x"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                cfg.Params(**bad)

    def test_field_names_use_the_symbols(self):
        names = {f.name for f in fields(cfg.Params)}
        self.assertTrue({"A", "B", "alpha", "tau", "rho", "m"} <= names)
        names = {f.name for f in fields(cfg.SearchConfig)}
        self.assertTrue({"omega", "top_m", "r_hc", "i_max"} <= names)


def _four(**over):
    """Four students sharing slots {0, 1}; keyword lists override attributes per student."""
    base = dict(technical=[1, 1, 1, 1], speaking=[3, 3, 3, 3], prefers_lead=[0, 0, 0, 0],
                can_lead=[1, 1, 1, 1], background=[0, 1, 2, 0], ro=[1, 2, 4, 5], ca=[1, 2, 4, 5],
                interests=[1, 1, 1, 1], slots=[[0, 1]] * 4)
    base.update(over)
    st = [student(f"H{i}", base["slots"][i], base["technical"][i], base["speaking"][i],
                  base["prefers_lead"][i], base["can_lead"][i], base["background"][i],
                  base["ro"][i], base["ca"][i], base["interests"][i]) for i in range(4)]
    prob = Problem(dataset(st), cfg.Params())
    return prob, prob.terms(0b1111)


class TestPenalties(unittest.TestCase):
    """Each P_j(G) against its formula on hand-made groups."""

    def test_technical(self):
        self.assertEqual(_four(technical=[0, 0, 0, 1])[1]["technical"], 0)
        self.assertEqual(_four(technical=[0, 0, 0, 0])[1]["technical"], 1)   # max(0, m − T)/m

    def test_speaking(self):
        for best, want in [(5, 0), (4, 0), (3, 1 / 3), (2, 2 / 3), (1, 1)]:   # (ρ − best)/(ρ − 1)
            self.assertAlmostEqual(_four(speaking=[1, 1, 1, best])[1]["speaking"], want)

    def test_leadership(self):
        t = _four(prefers_lead=[1, 1, 0, 0])[1]["leadership"]                # (L − 1)/(n − 1)
        self.assertAlmostEqual(t, 1 / 3)
        self.assertEqual(_four(can_lead=[0, 0, 0, 0])[1]["leadership"], 1)   # 𝟙[B_G = 0]
        self.assertEqual(_four(can_lead=[0, 0, 0, 1])[1]["leadership"], 0)

    def test_background(self):
        self.assertAlmostEqual(_four(background=[0, 0, 1, 1])[1]["background"], 2 / 3)  # (n − D)/(n − 1)
        self.assertEqual(_four(background=[0, 1, 2, 0])[1]["background"], 1 / 3)
        self.assertEqual(_four(background=[0, 0, 0, 0])[1]["background"], 1)

    def test_interest(self):
        self.assertEqual(_four(interests=[1, 1, 1, 2])[1]["interest"], 0.25)  # 1 − max_t c_t/n
        self.assertEqual(_four(interests=[0, 0, 0, 0])[1]["interest"], 1)
        self.assertEqual(_four(interests=[3, 1, 1, 1])[1]["interest"], 0)

    def test_personality(self):
        # RO = 1,1,5,5 -> Var 4 = V_max(4); CA constant -> Var 0  =>  1 − 4/(2·4) = 0.5
        t = _four(ro=[1, 1, 5, 5], ca=[3, 3, 3, 3])[1]["personality"]
        self.assertAlmostEqual(t, 0.5)
        self.assertAlmostEqual(_four(ro=[1, 1, 5, 5], ca=[1, 5, 1, 5])[1]["personality"], 0)
        self.assertAlmostEqual(_four(ro=[3] * 4, ca=[3] * 4)[1]["personality"], 1)
        for n, vmax in [(4, 4.0), (5, 3.84)]:                                 # 16·⌊n²/4⌋/n²
            self.assertAlmostEqual(16 * (n * n // 4) / (n * n), vmax)

    def test_availability(self):
        for shared, want in [(1, 1), (2, 2 / 3), (3, 1 / 3), (4, 0), (6, 0)]:   # (τ − A_G)/(τ − α)
            t = _four(slots=[list(range(shared))] * 4)[1]["availability"]
            self.assertAlmostEqual(t, want)

    def test_cost_is_weighted_sum(self):
        prob, terms = _four(speaking=[1, 2, 2, 3], background=[0, 0, 1, 1], slots=[[0, 1]] * 4)
        w = cfg.Params().weights
        self.assertAlmostEqual(prob.cost(0b1111), sum(w[t] * v for t, v in terms.items()))

    def test_penalties_in_unit_interval(self):
        for seed in range(3):
            prob = Problem(make_synthetic(12, seed, p_slot=0.6), SMALL)
            for G in prob.table().mask.tolist():
                for term, v in prob.terms(G).items():
                    self.assertTrue(-1e-12 <= v <= 1 + 1e-12, term)


def _state_dataset(bound: str = "counting"):
    """Nine students for the heuristic terms: 𝒦(9) = {2} with A = 4, B = 5."""
    st = []
    for i in range(9):
        slots = [0] if i < 3 else ([0, 1] if i < 5 else list(range(10)))   # d = 1,1,1,2/3,2/3,0...
        st.append(student(f"R{i}", slots, technical=int(i == 0), speaking=3, prefers_lead=int(i < 3),
                          can_lead=int(i < 3), background=0, ro=3, ca=3, interests=1))
    return Problem(dataset(st), cfg.Params(), bound)


class TestHeuristicTerms(unittest.TestCase):
    """Each term of H(R) against its formula on a hand-made state."""

    def test_terms(self):
        prob = _state_dataset()
        parts = prob.h_parts(prob.ds.full_mask)
        self.assertEqual(parts["k_range"], (2, 2))
        self.assertAlmostEqual(parts["technical"], 2 * max(0, 1 * 2 - 1) / 1)           # T_R = 1
        self.assertAlmostEqual(parts["speaking"], 2 * max(0, 2 - 0) / (4 - 1))          # Q_R = 0
        self.assertAlmostEqual(parts["leadership"], 2 * (max(0, 3 - 2) / 4 + max(0, 2 - 3)))
        self.assertAlmostEqual(parts["background"], 1 * max(0, 9 - min(9, 2)) / 4)      # one category
        # d sorted: 1, 1, 1, 2/3, 2/3 -> d_(1) + d_(6) + ... = 1
        self.assertAlmostEqual(parts["availability"], 3 * 1.0)
        five = sum(parts[t] for t in ("technical", "speaking", "leadership", "background", "availability"))
        self.assertAlmostEqual(parts["h"], five)                     # counting terms only
        H = _state_dataset("H").h_parts(prob.ds.full_mask)          # H adds S_IP, then takes max(H_count, S)
        self.assertAlmostEqual(H["H_count"], five + H["S_IP"])      # (r_low = 3 = ρ − 1: same h_speak)
        self.assertEqual(H["h"], max(H["H_count"], H["S"]))

    def test_infinite_when_no_group_count_fits(self):
        prob = _state_dataset()
        self.assertEqual(prob.h(mask_of(range(3))), INF)            # 𝒦(3) = ∅ with A = 4
        self.assertEqual(prob.h(0), 0.0)                             # H(∅) = 0

    def test_structural_check(self):
        st = [student(f"X{i}", [0, 1]) for i in range(8)] + [student("Y", [5])]
        prob = Problem(dataset(st), cfg.Params())
        self.assertEqual(prob.h(prob.ds.full_mask), INF)            # Y has no compatible partner
        self.assertNotEqual(prob.h(mask_of(range(8))), INF)


class TestAdmissibility(unittest.TestCase):
    """H(R) <= optimal cost-to-go, checked against brute force on random states."""

    def _check(self, params, bound):
        rng = random.Random(1)
        for seed in range(5):
            prob = Problem(make_synthetic(11, seed), params, bound)
            opt = brute_force(prob)
            for _ in range(60):
                R = sum(1 << i for i in range(prob.ds.n) if rng.random() < 0.75)
                for k in ([None] if not prob.fixed_k else range(1, 4)):
                    s = prob.pack(R, k)
                    self.assertLessEqual(prob.h(s), opt(s) + 1e-9, f"seed={seed} R={bin(R)} k={k}")

    def test_counting_terms_only_free_k(self):
        self._check(SMALL, "counting")

    def test_counting_terms_only_fixed_k(self):
        self._check(FIXED, "counting")

    def test_H_free_k(self):
        self._check(SMALL, "H")

    def test_H_fixed_k(self):
        self._check(FIXED, "H")

    def test_H_is_never_weaker_than_the_counting_terms_at_root(self):
        for seed in range(5):
            ds = make_synthetic(12, seed)
            a = Problem(ds, SMALL, "counting").h(ds.full_mask)
            b = Problem(ds, SMALL, "H").h(ds.full_mask)
            self.assertGreaterEqual(b + 1e-9, a)

    def test_H_is_the_max_of_H_count_and_S(self):
        rng = random.Random(2)
        for seed in range(3):
            prob = Problem(make_synthetic(12, seed), SMALL, "H")
            share, share_IP = prob.shares()
            for _ in range(30):
                R = sum(1 << i for i in range(prob.ds.n) if rng.random() < 0.8)
                parts = prob.h_parts(R)
                if parts is None or R == 0:
                    continue
                five = sum(parts[t] for t in ("technical", "speaking", "leadership", "background", "availability"))
                self.assertAlmostEqual(parts["S"], sum(share[i] for i in range(prob.ds.n) if R >> i & 1))
                self.assertAlmostEqual(parts["S_IP"], sum(share_IP[i] for i in range(prob.ds.n) if R >> i & 1))
                self.assertAlmostEqual(parts["H_count"], five + parts["S_IP"])
                self.assertEqual(parts["h"], max(parts["H_count"], parts["S"]))


class TestAnchor(unittest.TestCase):
    def test_fewest_slots_then_rarer_profile_then_index(self):
        # can_lead is rarer (2 holders) than technical (4 holders)
        st = [student("a", [0, 1, 2], technical=1, can_lead=0),     # rarity 4 (technical)
              student("b", [0, 1, 2], technical=0, can_lead=1),     # rarity 2 (leadership)
              student("c", [0, 1, 2], technical=0, can_lead=0),     # holds nothing -> last
              student("d", [0, 1], technical=1, can_lead=1),        # fewest slots -> first
              student("e", [0, 1, 2, 3], technical=1, can_lead=0),
              student("f", [0, 1, 2], technical=1, can_lead=0)]     # same as a, higher index
        ds = dataset(st)
        self.assertEqual(ds.order, [3, 1, 0, 5, 2, 4])

    def test_peers_anchor_rule(self):
        ds = make_synthetic(12, 3, anchor="peers")
        key = [(popcount(ds.compat[i]), popcount(ds.slots[i]), i) for i in range(ds.n)]
        self.assertEqual(ds.order, sorted(range(ds.n), key=lambda i: key[i]))


class TestSynthetic(unittest.TestCase):
    def test_reproducible_and_meta_matches_background(self):
        a, b = make_synthetic(20, 4), make_synthetic(20, 4)
        self.assertEqual([vars(s) for s in a.students], [vars(s) for s in b.students])
        for s in a.students:
            self.assertEqual(s.meta["background"], a.background_names[s.background])


if __name__ == "__main__":
    unittest.main()
