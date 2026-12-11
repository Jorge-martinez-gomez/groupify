"""Search: successors, exact/restricted A*, hill climbing, DFS-BB (against brute force)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E402

import random
import time
import unittest

from helpers import FIXED, SMALL, brute_force, dfbb_reference

from groupify import config as cfg
from groupify import evaluate
from groupify.bits import members, popcount
from groupify.dfbb import dfbb
from groupify.improve import descend, hill_climb, neighbours
from groupify.problem import INF, Problem
from groupify.search import astar, successors, successors_reference
from groupify.synthetic import make_synthetic
from groupify.tracing import AStarTrace, BnBTrace, HillClimbTrace

EXACT = cfg.SearchConfig(omega=1.0, top_m=None, astar_expansions=None)
NO_LIMIT = cfg.SearchConfig(bb_time=None, workers=1)


class TestSuccessors(unittest.TestCase):
    def test_successors_respect_hard_constraints(self):
        prob = Problem(make_synthetic(12, 2), SMALL)
        for G, c, s2 in successors(prob, prob.start_state()):
            self.assertTrue(prob.is_valid_group(G))
            self.assertEqual(G | prob.R_of(s2), prob.ds.full_mask)
            self.assertEqual(G & prob.R_of(s2), 0)
            self.assertTrue(G >> prob.ds.order[0] & 1)                     # contains the anchor
            self.assertTrue(prob.remainder_ok(popcount(prob.R_of(s2))))

    def test_table_and_reference_give_identical_successors(self):
        rng = random.Random(0)
        for params in (SMALL, FIXED, cfg.Params()):
            for seed in range(3):
                ds = make_synthetic(15, seed, p_slot=0.5)
                fast, ref = Problem(ds, params), Problem(ds, params, use_table=False)
                for _ in range(30):
                    R = sum(1 << i for i in range(ds.n) if rng.random() < 0.8) or 1
                    for k in ([None] if not fast.fixed_k else [2, 3]):
                        s = fast.pack(R, k)
                        self.assertEqual(successors(fast, s), successors_reference(ref, s))

    def test_anchor_gives_each_partition_exactly_once(self):
        """Number of root-to-goal paths = number of valid partitions (counted by brute force)."""
        prob = Problem(make_synthetic(10, 5, p_slot=0.7), SMALL)

        def paths(s):
            if prob.R_of(s) == 0:
                return 1
            return sum(paths(s2) for _, _, s2 in successors(prob, s))

        def partitions(R):          # canonical: group containing the lowest remaining student
            if R == 0:
                return 1
            a = members(R)[0]
            rest = [j for j in members(R) if j != a]
            tot = 0

            def go(G, size, start):
                nonlocal tot
                if size >= 3 and prob.is_valid_group(G) and prob.remainder_ok(popcount(R) - size):
                    tot += partitions(R ^ G)
                if size == 4:
                    return
                for idx in range(start, len(rest)):
                    go(G | 1 << rest[idx], size + 1, idx + 1)

            go(1 << a, 1, 0)
            return tot

        self.assertEqual(paths(prob.start_state()), partitions(prob.ds.full_mask))


class TestAStar(unittest.TestCase):
    def test_exact_astar_matches_brute_force(self):
        for params in (SMALL, FIXED):
            for seed in range(5):
                prob = Problem(make_synthetic(12, seed), params)
                exact = brute_force(prob)(prob.start_state())
                res = astar(prob, EXACT)
                if exact == INF:
                    self.assertEqual(res.status, "no_solution")
                    continue
                self.assertTrue(res.optimal)
                self.assertAlmostEqual(res.cost, exact, places=9, msg=f"seed={seed}")
                self.assertEqual(evaluate.check_hard(prob, res.groups), [])

    def test_restricted_astar_is_not_flagged_optimal(self):
        prob = Problem(make_synthetic(14, 1, p_slot=0.55), SMALL)
        res = astar(prob, cfg.SearchConfig(omega=2.0, top_m=5))
        self.assertEqual(res.status, "ok")
        self.assertFalse(res.optimal)
        self.assertEqual(evaluate.check_hard(prob, res.groups), [])

    def test_restricted_astar_identical_with_and_without_table(self):
        # the table path ranks the successors in numpy, the reference path in a Python loop
        for seed in range(4):
            for bound in cfg.BOUNDS:
                ds = make_synthetic(16, seed, p_slot=0.55)
                for omega, top_m, tie in ((3.0, 6, None), (2.0, 4, seed + 1), (1.5, None, 3)):
                    conf = cfg.SearchConfig(omega=omega, top_m=top_m)
                    a = astar(Problem(ds, SMALL, bound), conf, tie_seed=tie)
                    b = astar(Problem(ds, SMALL, bound, use_table=False), conf, tie_seed=tie)
                    self.assertEqual((a.groups, a.cost, a.expanded, a.successors_evaluated, a.added_to_frontier),
                                     (b.groups, b.cost, b.expanded, b.successors_evaluated, b.added_to_frontier))

    def test_counters_successors_evaluated_and_added_to_frontier(self):
        # both counters recomputed from their definitions, replaying the expansions of the run in
        # order with the plain successor function: successors evaluated = valid successors (finite H)
        # of each expanded state; added to the frontier = those kept by Top-M (by f_ω, then G) whose
        # state was not already reached with a lower or equal g. The page's per-step numbers add up
        # to the same totals.
        for seed in range(3):
            prob = Problem(make_synthetic(12, seed), SMALL, use_table=False)
            for conf in (EXACT, cfg.SearchConfig(omega=2.0, top_m=4)):
                t = AStarTrace(prob, max_nodes=10 ** 6, max_children=10 ** 6)
                res = astar(prob, conf, tracer=t)
                T = t.to_dict()
                self.assertFalse(T["truncated"])
                nodes = {n["id"]: n for n in T["nodes"]}
                best_g, evaluated, added = {prob.start_state(): 0.0}, 0, 0
                for e in T["expansions"]:
                    path, nid = [], e["id"]
                    while nodes[nid]["p"] != -1:
                        path.append(sum(1 << i for i in nodes[nid]["G"]))
                        nid = nodes[nid]["p"]
                    R, g = prob.ds.full_mask, 0.0
                    for G in reversed(path):
                        R, g = R ^ G, g + prob.cost(G)
                    self.assertEqual(g, best_g[R])                 # expanded with the best g of its state
                    kids = sorted((g + c + conf.omega * prob.h(s2), G, g + c, s2)
                                  for G, c, s2 in successors_reference(prob, R) if prob.h(s2) != INF)
                    evaluated += len(kids)
                    for _, _, g2, s2 in kids[:conf.top_m]:
                        if g2 < best_g.get(s2, INF):
                            best_g[s2] = g2
                            added += 1
                self.assertEqual((res.successors_evaluated, res.added_to_frontier), (evaluated, added))
                self.assertEqual(sum(e["successors"] for e in T["expansions"]), evaluated)
                self.assertEqual(sum(e["pushed"] for e in T["expansions"]), added)
                self.assertLess(added, evaluated)

    def test_deadline_stops_restricted_astar(self):
        prob = Problem(make_synthetic(16, 1, p_slot=0.55), SMALL)
        res = astar(prob, cfg.SearchConfig(omega=3.0, top_m=6), deadline=time.time() - 1.0)
        self.assertEqual((res.status, res.groups, res.optimal), ("limit", [], False))

    def test_seeded_tie_breaking_is_reproducible(self):
        prob = Problem(make_synthetic(16, 2, p_slot=0.55), SMALL)
        conf = cfg.SearchConfig(omega=2.0, top_m=8)
        self.assertEqual(astar(prob, conf, tie_seed=7).groups, astar(prob, conf, tie_seed=7).groups)


class TestHillClimbing(unittest.TestCase):
    def _start(self, seed):
        prob = Problem(make_synthetic(14, seed, p_slot=0.55), SMALL)
        return prob, astar(prob, cfg.SearchConfig(omega=3.0, top_m=5)).groups

    def test_preserves_sizes_and_validity_and_never_worsens(self):
        for seed in range(4):
            prob, start = self._start(seed)
            res = hill_climb(prob, start, cfg.SearchConfig())
            self.assertLessEqual(res.cost, prob.total_cost(start) + 1e-9)
            self.assertEqual(evaluate.check_hard(prob, res.groups), [])
            self.assertEqual(sorted(popcount(G) for G in res.groups), sorted(popcount(G) for G in start))

    def test_best_improvement_and_local_optimum(self):
        for seed in range(4):
            prob, start = self._start(seed)
            tr = HillClimbTrace(prob)
            res = hill_climb(prob, start, cfg.SearchConfig(), tracer=tr)
            groups = list(start)
            for ev in tr.events:
                if ev["type"] != "move":
                    continue
                best = min(d for d, *_ in neighbours(prob, groups))           # brute force
                self.assertAlmostEqual(ev["delta"], best, places=4)
                groups = [sum(1 << i for i in g) for g in ev["groups"]]
            # no improving swap remains
            self.assertGreaterEqual(min((d for d, *_ in neighbours(prob, res.groups)), default=0), -1e-9)

    def test_swaps_only_by_default(self):
        prob, start = self._start(1)
        for d, i, j, Ni, Nj in neighbours(prob, start):
            self.assertEqual(popcount(Ni), popcount(start[i]))
            self.assertEqual(popcount(Nj), popcount(start[j]))
            self.assertEqual(popcount(Ni ^ start[i]), 2)                    # one student out, one in

    def test_i_max_caps_the_iterations(self):
        prob, start = self._start(2)
        groups, it = descend(prob, start, i_max=1)
        self.assertLessEqual(it, 1)

    def test_optional_settings_stay_valid(self):
        prob, start = self._start(3)
        res = hill_climb(prob, start, cfg.SearchConfig(hc_moves=True, hc_kicks=3))
        self.assertEqual(evaluate.check_hard(prob, res.groups), [])


class TestBranchAndBound(unittest.TestCase):
    def test_matches_brute_force_and_reference(self):
        for params in (SMALL, FIXED):
            for seed in range(5):
                for bound in cfg.BOUNDS:
                    prob = Problem(make_synthetic(12, seed), params, bound)
                    exact = brute_force(prob)(prob.start_state())
                    res = dfbb(prob, NO_LIMIT)
                    ref_cost, _ = dfbb_reference(Problem(prob.ds, params, bound, use_table=False))
                    if exact == INF:
                        self.assertEqual(res.status, "no_solution")
                        continue
                    self.assertTrue(res.optimal)
                    self.assertAlmostEqual(res.cost, exact, places=9)
                    self.assertAlmostEqual(res.cost, ref_cost, places=12)
                    self.assertEqual(evaluate.check_hard(prob, res.groups), [])

    def test_warm_start_and_transposition_do_not_change_the_optimum(self):
        for seed in range(4):
            ds = make_synthetic(14, seed, p_slot=0.55)
            prob = Problem(ds, SMALL)
            start = astar(prob, cfg.SearchConfig(omega=3.0, top_m=5)).groups
            a = dfbb(prob, NO_LIMIT, incumbent=start)
            b = dfbb(prob, cfg.SearchConfig(bb_time=None, transposition=False))
            c = dfbb(Problem(ds, SMALL, use_table=False), NO_LIMIT)
            self.assertTrue(a.optimal and b.optimal and c.optimal)
            self.assertAlmostEqual(a.cost, b.cost, places=12)
            self.assertAlmostEqual(a.cost, c.cost, places=12)
            self.assertLessEqual(a.cost, prob.total_cost(start) + 1e-12)

    def test_time_limit_is_not_optimal(self):
        prob = Problem(make_synthetic(24, 0, p_slot=0.6), cfg.Params())
        res = dfbb(prob, cfg.SearchConfig(bb_time=0.0))
        self.assertFalse(res.optimal)


class TestTraces(unittest.TestCase):
    def test_traces_are_consistent(self):
        prob = Problem(make_synthetic(12, 1), SMALL)
        t = AStarTrace(prob)
        r = astar(prob, EXACT, tracer=t)
        d = t.to_dict()
        ids = {n["id"] for n in d["nodes"]}
        self.assertTrue(all(n["p"] in ids or n["p"] == -1 for n in d["nodes"]))
        self.assertEqual(len(d["expansions"]), r.expanded)
        self.assertEqual(d["total_expansions"], r.expanded)
        self.assertEqual(d["goal_after"], r.expanded)
        by_id = {n["id"]: n for n in d["nodes"]}
        path_groups = sorted(sorted(by_id[i]["G"]) for i in d["final_path"] if by_id[i]["G"])
        self.assertEqual(path_groups, sorted(members(G) for G in r.groups))
        hc = HillClimbTrace(prob)
        hill_climb(prob, r.groups, cfg.SearchConfig(), tracer=hc)
        self.assertEqual(hc.events[0]["type"], "start")

    def test_astar_drawing_root_has_f_omega_and_exists_without_a_partition(self):
        prob = Problem(make_synthetic(12, 1), SMALL)
        h0 = prob.h(prob.start_state())
        t = AStarTrace(prob)
        astar(prob, cfg.SearchConfig(omega=3.0, top_m=5), tracer=t)
        root = t.to_dict()["nodes"][0]
        self.assertEqual((root["id"], root["g"]), (0, 0.0))
        self.assertAlmostEqual(root["f"], 3.0 * h0, places=3)            # f_ω = g + ω·H at the root too
        dead = Problem(make_synthetic(12, 1), cfg.Params(A=5, B=5))        # H = ∞: no partition exists
        t = AStarTrace(dead)
        r = astar(dead, cfg.SearchConfig(omega=3.0, top_m=5), tracer=t)
        self.assertEqual((r.status, r.expanded), ("no_solution", 0))
        self.assertEqual(len(t.to_dict()["nodes"]), 1)                    # the page still has a root to show

    def test_dfbb_is_the_same_search_with_and_without_the_tracer(self):
        # the drawing shows the real search: same result, same counters by depth, and every
        # recorded visit is counted (visits = expanded + pruned by the test + already seen + goals)
        for seed in range(4):
            prob = Problem(make_synthetic(12, seed), SMALL)
            bb = BnBTrace(prob, max_nodes=10 ** 6)
            traced = dfbb(prob, NO_LIMIT, tracer=bb)
            plain = dfbb(prob, NO_LIMIT)
            self.assertEqual((traced.cost, traced.groups, traced.expanded), (plain.cost, plain.groups, plain.expanded))
            self.assertEqual(traced.extra["by_depth"], plain.extra["by_depth"])
            self.assertEqual(bb.visited, plain.extra["visits"])
            st = {}
            for n in bb.nodes:
                st[n["st"]] = st.get(n["st"], 0) + 1
            self.assertEqual(st.get("expanded", 0), plain.expanded)
            self.assertEqual(st.get("pruned_bound", 0), plain.extra["pruned_bound"])
            self.assertEqual(sum(n.get("cut", 0) for n in bb.nodes), plain.extra["cut_by_break"])
            self.assertEqual(st.get("pruned_seen", 0), plain.extra["pruned_seen"])
            self.assertEqual(st.get("goal", 0) + st.get("goal_improved", 0), plain.extra["goals"])
            kids = {}
            for n in bb.nodes:
                kids[n["p"]] = kids.get(n["p"], 0) + 1
            for n in bb.nodes:                       # children tried <= children that could beat UB
                if n["st"] == "expanded":
                    self.assertLessEqual(kids.get(n["id"], 0), n["k"])

    def test_drawing_pass_is_the_start_of_the_full_drawing(self):
        from groupify.dfbb import draw_dfbb
        prob = Problem(make_synthetic(14, 2), SMALL)
        full = BnBTrace(prob, max_nodes=10 ** 6)
        dfbb(prob, NO_LIMIT, tracer=full)
        self.assertGreater(full.visited, 300)
        part = draw_dfbb(prob, NO_LIMIT, None, max_nodes=300)
        self.assertEqual(len(part["nodes"]), 300)
        self.assertEqual(part["visited"], 300)                 # it stops as soon as the drawing is full
        for a, b in zip(part["nodes"], full.nodes[:300]):
            a, b = dict(a), dict(b)
            if a["st"] == "expanded" and "k" not in a:         # the last node: stopped before its children
                b.pop("k", None)
            self.assertEqual(a, b)

    def test_truncated_astar_drawing_is_a_prefix_with_the_whole_path(self):
        prob = Problem(make_synthetic(16, 3, p_slot=0.55), SMALL)
        sc = cfg.SearchConfig(omega=1.5, top_m=None, astar_expansions=None)
        free = AStarTrace(prob, max_nodes=10 ** 6)
        r = astar(prob, sc, tracer=free)
        small = AStarTrace(prob, max_nodes=60)
        r2 = astar(prob, sc, tracer=small)
        self.assertEqual((r.cost, r.groups, r.expanded), (r2.cost, r2.groups, r2.expanded))   # tracing changes nothing
        d = small.to_dict()
        self.assertTrue(d["truncated"])
        E = len(d["expansions"])
        self.assertLess(E, r.expanded)
        self.assertEqual([e["id"] for e in d["expansions"]], [e["id"] for e in free.expansions[:E]])
        self.assertEqual(d["total_expansions"], r.expanded)
        self.assertEqual(d["goal_after"], r.expanded)
        self.assertEqual(d["frontier_series"][-1], [r.expanded, free.frontier[-1]])
        by_id = {n["id"]: n for n in d["nodes"]}
        self.assertEqual(d["final_path"], free.final_path)       # the whole path, also beyond the drawing
        self.assertEqual(len(d["final_path"]), len(r.groups) + 1)
        self.assertTrue(any(by_id[i].get("late") for i in d["final_path"]))
        expanded_at = {e["id"]: k for k, e in enumerate(free.expansions)}
        for n in d["nodes"]:                                     # what happened to every drawn node is known
            if n["x"] is not None:
                self.assertLess(n["x"], E)
            if n.get("xl") is not None:
                self.assertEqual(n["xl"], expanded_at[n["id"]])
                self.assertGreaterEqual(n["xl"], E)
            elif n["x"] is None and n["id"] in expanded_at:
                self.fail(f"node {n['id']} was expanded but the drawing does not say so")


class TestRhcSchedule(unittest.TestCase):
    def test_default_schedule_varies_omega_above_one(self):
        from groupify.pipeline import run_settings
        st = run_settings(cfg.SearchConfig())
        self.assertEqual(len(st), 8)
        self.assertEqual(st[0], (0, 3.0, None))                  # run 0: the default ω, canonical ties
        self.assertEqual([w for _, w, _ in st], [3.0, 2.5, 2.0, 2.75, 3.5, 4.0, 5.0, 6.0])
        self.assertEqual(len({w for _, w, _ in st}), 8)
        for omega in (1.2, 1.5, 3.0, 10.0):                      # every ω_r > 1 whenever ω > 1
            self.assertTrue(all(w > 1.0 for _, w, _ in run_settings(cfg.SearchConfig(omega=omega))))


if __name__ == "__main__":
    unittest.main()
