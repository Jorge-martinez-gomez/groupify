"""Tests on the real survey. They run only if data/Survey_1.csv exists (or GROUPIFY_CSV is set);
they check aggregate numbers only."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E402

import unittest

from helpers import SURVEY_CSV

from groupify import config as cfg
from groupify import data, evaluate
from groupify.bits import popcount
from groupify.pipeline import run_pipeline
from groupify.problem import Problem


@unittest.skipUnless(SURVEY_CSV, "survey not found: put it in data/Survey_1.csv or set GROUPIFY_CSV")
class TestSurvey(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = data.load_survey(SURVEY_CSV)

    def test_import_counts(self):
        ds = self.ds
        self.assertEqual(ds.n, 44)
        self.assertEqual(popcount(ds.technical_mask), 41)
        self.assertEqual(popcount(ds.confident_mask), 19)
        self.assertEqual(popcount(ds.prefers_lead_mask), 3)
        self.assertEqual(popcount(ds.can_lead_mask), 27)
        self.assertEqual(sum(popcount(m) for m in ds.background_masks), 44)

    def test_valid_groups(self):
        prob = Problem(self.ds, cfg.Params())
        self.assertEqual(prob.table().count, 181_219)       # valid groups of the survey
        parts = prob.h_parts(prob.start_state())            # H at the root
        self.assertAlmostEqual(parts["counting"], 3.5)      # five counting terms
        self.assertAlmostEqual(parts["H_count"], 3.5 + parts["S_IP"])
        self.assertAlmostEqual(parts["h"], 10.923, places=3)
        self.assertEqual(parts["h"], parts["S"])            # H = max(H_count, S) = S here
        self.assertAlmostEqual(prob.with_bound("counting").h(prob.start_state()), 3.5)

    def test_pipeline_gives_valid_assignment_better_than_random(self):
        prob = Problem(self.ds, cfg.Params())
        res, stages = run_pipeline(prob, cfg.SearchConfig(r_hc=2, bb_time=2.0, workers=1), log=lambda *_: None)
        self.assertEqual(evaluate.check_hard(prob, res.groups), [])
        self.assertLessEqual(res.cost, stages["hill"].cost + 1e-12)
        self.assertLessEqual(stages["hill"].cost, stages["astar"].cost + 1e-12)
        self.assertLess(res.cost, evaluate.random_baseline(prob, 300)["best_cost"])


if __name__ == "__main__":
    unittest.main()
