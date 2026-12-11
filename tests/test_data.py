"""Survey input and run checks: bad CSV values and impossible settings are refused with a short,
plain message (made-up CSV with the survey's headers, no real answers)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E402

import contextlib
import io
import unittest
import warnings
from dataclasses import replace

from helpers import csv_text, survey_csv

from groupify import config as cfg
from groupify import data
from groupify.pipeline import check, run_method
from groupify.problem import Problem
from groupify.synthetic import make_synthetic

SPEAKING, RO, CA = 10, 8, 9          # 1-based columns of the ratings in survey_csv


def load(header, rows, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return data.load_survey(csv_text(header, rows, **kw), from_text=True)


class TestCsvInput(unittest.TestCase):
    def test_made_up_survey_loads(self):
        header, rows = survey_csv(16)
        ds = load(header, rows)
        self.assertEqual(ds.n, 16)
        self.assertEqual([s.speaking for s in ds.students], [int(r[SPEAKING - 1]) for r in rows])
        self.assertEqual([s.creative_analytical for s in ds.students], [int(r[CA - 1]) for r in rows])

    def test_ratings_outside_1_to_5_or_not_whole_are_refused_with_row_and_column(self):
        # a rating outside the scale would put P_speaking or P_personality outside [0, 1] and could
        # make H overestimate (no longer admissible): such a file is refused
        for col, key in ((SPEAKING, "speaking"), (RO, "reserved_outgoing"), (CA, "creative_analytical")):
            for bad in ("0", "6", "9", "-1", "2.5", "abc", "4 stars"):
                header, rows = survey_csv(16)
                rows[2][col - 1] = bad                      # third student = spreadsheet row 4
                with self.assertRaises(ValueError, msg=(key, bad)) as e:
                    load(header, rows)
                self.assertTrue(str(e.exception).startswith(f"row 4, column {col} ({key}): "), str(e.exception))
                self.assertIn("from 1 to 5", str(e.exception))

    def test_whole_numbers_written_as_decimals_and_missing_ratings(self):
        header, rows = survey_csv(16)
        rows[0][SPEAKING - 1] = "4.0"
        rows[1][SPEAKING - 1] = ""                          # missing: neutral 3, with a warning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ds = data.load_survey(csv_text(header, rows), from_text=True)
        self.assertEqual((ds.students[0].speaking, ds.students[1].speaking), (4, 3))
        self.assertTrue(any("missing 'speaking'" in str(x.message) for x in w))

    def test_files_that_are_not_the_survey(self):
        header, rows = survey_csv(16)
        cases = {
            "lacks the survey columns 'Teamwork preference'":
                csv_text([h for h in header if h != cfg.COLUMNS["teamwork"]],
                         [r[:10] + r[11:] for r in rows]),
            "no students": csv_text(header, []),
            "comma-separated": csv_text(header, rows, delimiter=";"),
            "none of the survey columns": csv_text(["a", "b"], [["1", "2"]]),
            "only 1 student": csv_text(header, rows[:1]),
            "not a readable CSV": "",
        }
        for msg, text in cases.items():
            with self.assertRaises(ValueError, msg=msg) as e:
                data.load_survey(text, from_text=True)
            self.assertIn(msg, str(e.exception))
            self.assertNotIn("\n", str(e.exception))

    def test_unknown_availability_answers_are_reported(self):
        header, rows = survey_csv(16)
        rows[0][13] = "Mornin, Evening"
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ds = data.load_survey(csv_text(header, rows), from_text=True)
        self.assertTrue(any("'Mornin' (1x)" in str(x.message) for x in w))
        self.assertEqual(ds.n, 16)


class TestRunChecks(unittest.TestCase):
    def test_no_valid_partition_is_explained(self):
        ds = make_synthetic(12, 0)
        cases = [(cfg.Params(A=5, B=5), "12 students cannot be split into groups of 5 students"),
                 (cfg.Params(A=2, B=2, K=5), "12 students cannot be split into 5 groups of 2 students"),
                 (cfg.Params(alpha=8, tau=9), "share at least α = 8 free slots with fewer than 3 other students"),
                 (cfg.Params(alpha=4, tau=6), "1 of the 12 students (T12) shares at least α = 4")]
        for params, msg in cases:
            prob = Problem(ds, params)
            self.assertEqual(prob.h(prob.start_state()), float("inf"))          # H = ∞ at the root
            self.assertIn(msg, prob.infeasible_reason())
            with self.assertRaisesRegex(ValueError, "no valid partition exists"):
                run_method(prob, "pipeline", cfg.SearchConfig(workers=1), log=lambda *_: None)
        prob = Problem(ds, cfg.Params())
        self.assertIsNone(prob.infeasible_reason())
        for bound in cfg.BOUNDS:
            self.assertLess(prob.with_bound(bound).h(prob.start_state()), float("inf"))

    def test_search_settings(self):
        for bad in ({"top_m": 0}, {"r_hc": 0}, {"astar_expansions": 0}):
            with self.assertRaises(ValueError, msg=str(bad)):
                cfg.SearchConfig(**bad)
        cfg.SearchConfig(top_m=None)                          # None = keep every child
        prob = Problem(make_synthetic(10, 0), cfg.Params(A=3, B=4))
        for omega in (1.0, 0.5):                              # restricted A* needs ω > 1 ...
            for method in ("pipeline", "hill", "restricted"):
                with self.assertRaisesRegex(ValueError, r"restricted A\* needs ω > 1"):
                    check(prob, method, cfg.SearchConfig(omega=omega))
            check(prob, "astar", cfg.SearchConfig(omega=omega))   # ... exact A* uses ω = 1 anyway
        res, _ = run_method(prob, "astar", cfg.SearchConfig(omega=1.0), log=lambda *_: None)
        self.assertTrue(res.optimal)

    def test_cli_reports_bad_settings_in_one_line(self):
        from groupify.__main__ import main
        for argv, msg in ((["--top-m", "0"], "M (children kept per expansion) must be >= 1"),
                          (["--omega", "1"], "restricted A* needs ω > 1"),
                          (["--r-hc", "0"], "R_HC"),
                          (["--A", "5", "--B", "5"], "cannot be split")):
            err = io.StringIO()
            with warnings.catch_warnings(), contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:
                main(argv + ["--synthetic", "12"])
            self.assertEqual(e.exception.code, 2)
            self.assertIn(msg, err.getvalue())
            self.assertNotIn("Traceback", err.getvalue())

    def test_hill_method_reports_its_total_time_and_runs_no_dfbb(self):
        prob = Problem(make_synthetic(14, 1), cfg.Params(A=3, B=4))
        res, stages = run_method(prob, "hill", replace(cfg.SearchConfig(), workers=1, r_hc=3), log=lambda *_: None)
        self.assertNotIn("bnb", stages)
        self.assertIs(res, stages["hill"])
        self.assertGreaterEqual(res.extra["total_seconds"], stages["astar"].seconds)


if __name__ == "__main__":
    unittest.main()
