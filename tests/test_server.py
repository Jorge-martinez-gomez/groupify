"""Web server: request -> result JSON, background jobs, progress and the Stop button (synthetic data)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E402

import json
import time
import unittest

from groupify import server

#: the page's "Small example" (default parameters, as the page sends them)
LEARN = {"dataset": {"source": "synthetic", **server.EXAMPLE}, "params": {}, "method": "pipeline", "search": {}}


class TestServer(unittest.TestCase):
    def test_small_example_returns_all_three_traced_algorithms(self):
        traces = {}
        out = server.run_request(LEARN, None, traces)
        json.dumps(out)                                         # JSON-safe
        n = server.EXAMPLE["synthetic_n"]
        self.assertEqual(set(out["stages"]), {"astar", "hill", "bnb"})
        for k in ("astar", "hill", "bnb"):
            self.assertIsNotNone(out["stages"][k]["trace"])
        self.assertEqual(out["stages"]["bnb"]["trace"]["drawing"], "run")   # one process: the run itself is drawn
        self.assertTrue(out["result"]["optimal"])               # DFS-BB finished on the small example
        self.assertEqual(out["hard_errors"], [])
        self.assertEqual(sorted(i for r in out["rows"] for i in r["members"]), list(range(n)))
        self.assertFalse(out["stopped"])
        v = out["validation"]                                   # the Results checklist
        self.assertEqual((v["assigned_once"], v["students"]), (n, n))
        self.assertEqual(v["size_ok"], v["groups"])
        self.assertEqual(v["slots_ok"], v["groups"])
        self.assertEqual(v["violations"], 0)
        lines = out["assignment_csv"].splitlines()              # Download groups (CSV)
        self.assertEqual(lines[0].split(",")[:2], ["group", "student"])
        self.assertEqual(len(lines), n + 1)
        # the A* and hill-climbing views show the start that led to the final partition; the
        # searches of every start stay on the server (sent on demand), not in the result
        best = out["stages"]["hill"]["extra"]["best_run"]
        run = next(r for r in out["runs"] if r["run"] == best)
        self.assertEqual(out["stages"]["astar"]["extra"]["omega"], run["omega"])
        self.assertEqual(out["stages"]["astar"]["trace"], traces[best]["astar_trace"])
        self.assertEqual(out["stages"]["hill"]["trace"], traces[best]["hill_trace"])
        self.assertEqual(sorted(traces), [r["run"] for r in out["runs"]])
        self.assertTrue(all(r["traced"] and "astar_trace" not in r for r in out["runs"]))
        a = out["first_anchor"]                                 # the Students tab sentence
        self.assertEqual(a["rule"], "rarity")
        slots = {s["i"]: len(s["slots"]) for s in out["students"]}
        self.assertEqual(a["slots"], min(slots.values()))
        self.assertEqual(a["slots"], slots[a["student"]])

    def test_job_reports_progress_and_finishes(self):
        job = server.Job(LEARN)
        job.thread.start()
        job.thread.join(60)
        st = job.status()
        self.assertEqual(server.Job({"method": "dfbb"}).progress, {"algorithm": "bnb"})   # first algorithm of the method
        self.assertEqual(st["state"], "done")
        self.assertIn("algorithm", st["progress"])
        self.assertIn("result", st)

    def test_stop_returns_the_best_partition_so_far(self):
        req = {"dataset": {"source": "synthetic", "synthetic_n": 40, "seed": 1}, "params": {},
               "method": "pipeline", "search": {"r_hc": 1, "bb_time": 120, "workers": 1}}
        job = server.Job(req)
        job.thread.start()
        t0 = time.time()
        while job.progress.get("algorithm") != "bnb" and job.thread.is_alive() and time.time() - t0 < 60:
            time.sleep(0.05)
        job.stop.set()                                          # Stop pressed during DFS-BB
        job.thread.join(60)
        out = job.status()["result"]
        self.assertTrue(out["stopped"])
        self.assertFalse(out["result"]["optimal"])
        self.assertEqual(out["hard_errors"], [])                # still a valid, complete partition

    def test_search_form_defaults_equal_the_config_defaults(self):
        sc = server.build_search({}, 44)
        d = server.cfg.SearchConfig()
        for k in ("omega", "top_m", "r_hc", "i_max", "time_limit", "rhc_budget", "bb_time", "astar_bound", "bound",
                  "hc_moves", "hc_kicks"):
            self.assertEqual(getattr(sc, k), getattr(d, k), k)
        self.assertEqual(sc.workers, server.default_workers())
        self.assertEqual(server.build_search({}, server.PARALLEL_MIN_N - 1).workers, 1)

    def test_dfbb_is_drawn_beside_a_parallel_run(self):
        # from PARALLEL_MIN_N students on DFS-BB uses several processes; the page still gets a drawing
        # (a one-process pass from the same UB), and the counters of the whole parallel run
        n = server.PARALLEL_MIN_N + 2
        req = {"dataset": {"source": "synthetic", "synthetic_n": n, "seed": 0}, "params": {}, "method": "pipeline",
               "search": {"workers": 2, "r_hc": 2, "bb_time": 3, "rhc_budget": 30},
               "trace": {"bnb_nodes": 400}}
        out = server.run_request(req)
        b = out["stages"]["bnb"]
        self.assertEqual(b["extra"]["workers"], 2)
        T = b["trace"]
        self.assertEqual(T["drawing"], "pass")
        self.assertEqual(len(T["nodes"]), min(400, T["visited"]))
        self.assertEqual(b["extra"]["visits"], sum(r["expanded"] + r["pruned_bound"] + r["pruned_seen"] + r["goals"]
                                                   for r in b["extra"]["by_depth"]))

    def test_trace_of_another_start_is_served_on_demand(self):
        import threading
        import urllib.request
        job = server.Job(LEARN)
        job.thread.start()
        job.thread.join(60)
        server.JOBS[job.id] = job
        srv = server.Server(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            run = job.result["runs"][-1]["run"]
            with urllib.request.urlopen(f"{base}/api/trace?job={job.id}&run={run}") as r:
                tr = json.loads(r.read())
            self.assertEqual(tr["astar_trace"]["kind"], "astar")
            self.assertEqual(job.result["job"], job.id)
        finally:
            srv.shutdown()
            srv.server_close()
            server.JOBS.pop(job.id, None)

    def test_exact_astar_is_refused_above_the_size_limit(self):
        n = server.EXACT_MAX_N + 2
        req = {"dataset": {"source": "synthetic", "synthetic_n": n, "seed": 0}, "params": {}, "method": "astar"}
        with self.assertRaisesRegex(ValueError, "exact A"):
            server.run_request(req)

    def test_runs_that_cannot_work_end_with_a_plain_message(self):
        # the page shows job.error as it is: no Python exception name, no traceback
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from helpers import csv_text, survey_csv
        header, rows = survey_csv(16)
        rows[0][9] = "9"                                       # speaking rating outside 1-5
        cases = [({"dataset": {"source": "synthetic", "synthetic_n": 12, "seed": 0}, "params": {"A": 5, "B": 5}},
                  "no valid partition exists: 12 students cannot be split into groups of 5 students"),
                 ({**LEARN, "search": {"omega": 1}}, "restricted A* needs ω > 1"),
                 ({**LEARN, "search": {"top_m": 0}}, "M (children kept per expansion) must be >= 1"),
                 ({"dataset": {"source": "survey", "csv_text": csv_text(header, rows)}, "params": {}},
                  "row 2, column 10 (speaking): '9' is not a rating from 1 to 5")]
        for req, msg in cases:
            job = server.Job(req)
            job.thread.start()
            job.thread.join(60)
            st = job.status()
            self.assertEqual(st["state"], "error")
            self.assertTrue(st["error"].startswith(msg), st["error"])

    def test_a_burst_of_connections_is_not_refused(self):
        # the page loads its fonts while it polls a run; the default listen queue (5) refused some
        # of these connections on Windows
        import threading
        import urllib.request
        self.assertGreaterEqual(server.Server.request_queue_size, 128)
        srv = server.Server(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}/style.css"
        go, errors = threading.Barrier(64), []

        def get():
            go.wait()
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    r.read()
            except OSError as e:
                errors.append(e)
        try:
            ts = [threading.Thread(target=get) for _ in range(64)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(60)
            self.assertEqual(errors, [])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_config_lists_the_page_datasets(self):
        old = dict(server.DEFAULT_CSV)
        try:
            server.DEFAULT_CSV.clear()
            server.DEFAULT_CSV["path"] = None
            self.assertIsNone(server.survey_size())
        finally:
            server.DEFAULT_CSV.clear()
            server.DEFAULT_CSV.update(old)
        self.assertEqual(server.SURVEY_SUBSET["subset_n"], 20)
        self.assertLessEqual(server.EXAMPLE["synthetic_n"], server.EXACT_MAX_N)

    def test_static_files_from_subfolders_only_under_web(self):
        import threading
        import urllib.error
        import urllib.request
        srv = server.Server(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            with urllib.request.urlopen(base + "/") as r:
                self.assertIn(b"Groupify", r.read())
            for bad in ("/../server.py", "/%2e%2e/server.py", "/missing.js"):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(base + bad)
                self.assertEqual(e.exception.code, 404)
                e.exception.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_fonts_are_bundled_and_nothing_loads_from_the_internet(self):
        import re
        import threading
        import urllib.request
        web = os.path.join(os.path.dirname(server.__file__), "web")
        for name in ("index.html", "style.css", "app.js"):
            with open(os.path.join(web, name), encoding="utf-8") as f:
                text = f.read()
            # links to the internet are not allowed in markup or styles (the SVG/MathML namespaces are not loads)
            loads = re.findall(r"""(?:src|href|url)\s*[=(]\s*["']?https?://""", text)
            self.assertEqual(loads, [], name)
        with open(os.path.join(web, "style.css"), encoding="utf-8") as f:
            urls = re.findall(r"url\(([^)]+)\)", f.read())
        self.assertGreaterEqual(len(urls), 14)
        for licence in ("OFL-SourceSerif4.txt", "OFL-IBMPlexSans.txt", "OFL-IBMPlexMono.txt"):
            self.assertTrue(os.path.exists(os.path.join(web, "fonts", licence)), licence)
        srv = server.Server(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            for u in set(urls):
                with urllib.request.urlopen(f"{base}/{u.strip(chr(34) + chr(39))}") as r:
                    self.assertEqual(r.status, 200)
                    self.assertEqual(r.headers["Content-Type"], "font/woff2")
                    self.assertEqual(r.read(4), b"wOF2")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
