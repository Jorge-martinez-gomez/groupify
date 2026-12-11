"""Local web server for the Groupify frontend (standard library only).

    python -m groupify.server                      # then open http://127.0.0.1:8000
    python -m groupify.server --csv path/to/survey.csv

Endpoints:  GET  /api/config           default settings and the datasets for the form
            POST /api/run              start a run in the background -> {"job": id}
            GET  /api/status?job=ID    progress while running; the full result when done
            GET  /api/trace?job=ID&run=R   the recorded searches of one R_HC start (loaded on demand)
            POST /api/stop?job=ID      stop the run; it returns the best solution found so far
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import os
import random
import threading
import time
import traceback
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import config as cfg
from . import data, evaluate
from .bits import members, popcount
from .parallel import default_workers
from .pipeline import OMEGA_STEPS, run_method
from .problem import Problem
from .search import Result
from .synthetic import make_synthetic

BASE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(BASE, "web")
ROOT = os.path.dirname(BASE)
DEFAULT_CSV: dict = {"path": None}
MAX_TIME = 600.0
#: below this cohort size, worker processes cost more to start than they save. Below it DFS-BB
#: runs in one process and is drawn from its own run; from it on, DFS-BB uses every worker and a
#: separate one-process pass draws its first visits (pipeline.run_pipeline)
PARALLEL_MIN_N = 30
#: exact A* (ω = 1, every successor kept) is offered up to this cohort size
EXACT_MAX_N = 16
#: the datasets of the page: a fixed random survey subset whose optimum DFS-BB proves in seconds
#: (one of the 20-student subsets of the DFS-BB benchmark), and a small synthetic example to learn from
SURVEY_SUBSET = {"subset_n": 20, "subset_seed": 20000}
EXAMPLE = {"synthetic_n": 12, "seed": 0}
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8", ".json": "application/json", ".png": "image/png",
        ".svg": "image/svg+xml", ".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8"}


# ------------------------------------------------------------------ helpers
def clean(obj: object) -> object:
    """Make an object JSON-safe (inf/nan -> None, tuples -> lists, numpy scalars -> python)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, float):
        return None if math.isinf(obj) or math.isnan(obj) else obj
    if hasattr(obj, "item"):
        return clean(obj.item())
    return obj


def _num(v, default=None, cast=float):
    """Parse an optional number from the form ('' or None -> default)."""
    if v is None or v == "":
        return default
    return cast(v)


def build_params(req: dict) -> cfg.Params:
    """Params from the form (the field names of cfg.Params)."""
    p = {}
    for key in ("A", "B", "alpha", "tau", "rho", "m"):
        if key in req and req[key] not in (None, ""):
            p[key] = int(req[key])
    if "K" in req:
        p["K"] = _num(req["K"], None, int)
    for t in cfg.TERMS:
        if req.get(f"w_{t}") not in (None, ""):
            p[f"w_{t}"] = float(req[f"w_{t}"])
    if req.get("anchor") in cfg.ANCHORS:
        p["anchor"] = req["anchor"]
    params = cfg.Params(**p)
    if params.B > 12:
        raise ValueError("group sizes must satisfy B <= 12")
    return params


def build_search(s: dict, n: int) -> cfg.SearchConfig:
    """SearchConfig from the form (one worker below PARALLEL_MIN_N students)."""
    d = cfg.SearchConfig()
    guide = s.get("guide")
    guide = None if guide in (None, "", "none", "off") else ("auto" if guide == "auto" else float(guide))
    workers = int(_num(s.get("workers"), default_workers(), int))
    return cfg.SearchConfig(
        omega=float(_num(s.get("omega"), d.omega)),
        top_m=_num(s["top_m"], None, int) if "top_m" in s else d.top_m,     # null = keep all
        astar_expansions=_num(s["astar_expansions"], None, int) if "astar_expansions" in s else d.astar_expansions,
        safety_time=min(float(_num(s.get("safety_time"), d.safety_time)), MAX_TIME),
        astar_bound=s.get("astar_bound") or d.astar_bound,
        r_hc=int(_num(s.get("r_hc"), d.r_hc, int)), i_max=int(_num(s.get("i_max"), d.i_max, int)),
        bb_time=min(float(_num(s.get("bb_time"), d.bb_time)), MAX_TIME), bound=s.get("bound") or d.bound,
        transposition=bool(s.get("transposition", True)),
        workers=max(1, workers) if n >= PARALLEL_MIN_N else 1, seed=int(_num(s.get("seed"), 0, int)),
        guide=guide, pool=_num(s.get("pool"), None, int),
        hc_moves=bool(s.get("hc_moves", False)), hc_kicks=int(_num(s.get("hc_kicks"), 0, int)))


def build_dataset(dset: dict, params: cfg.Params) -> data.Dataset:
    """Synthetic cohort, uploaded CSV text, or the server's survey (optionally a random subset)."""
    source = dset.get("source", "survey")
    if source == "synthetic":
        n = int(dset.get("synthetic_n", 12))
        if not 6 <= n <= 60:
            raise ValueError("synthetic dataset size must be between 6 and 60")
        return make_synthetic(n, int(dset.get("seed", 0)), alpha=params.alpha, anchor=params.anchor,
                              rho=params.rho)
    if dset.get("csv_text"):
        ds = data.load_survey(dset["csv_text"], params.alpha, params.anchor, params.rho, from_text=True)
    else:
        path = DEFAULT_CSV["path"]
        if not path or not os.path.exists(path):
            raise ValueError("no survey CSV on the server: start it with --csv FILE or upload one")
        ds = data.load_survey(path, params.alpha, params.anchor, params.rho)
    sub = _num(dset.get("subset_n"), None, int)
    if sub and sub < ds.n:
        rng = random.Random(int(dset.get("subset_seed", 0)))
        ds = ds.subset(rng.sample(range(ds.n), sub))
    return ds


def survey_size() -> int | None:
    """Number of students in the server's survey CSV (None without one); read once."""
    path = DEFAULT_CSV["path"]
    if not path or not os.path.exists(path):
        return None
    if DEFAULT_CSV.get("n_of") != path:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            DEFAULT_CSV["n"] = data.load_survey(path).n
        DEFAULT_CSV["n_of"] = path
    return DEFAULT_CSV["n"]


def students_json(ds: data.Dataset) -> list[dict]:
    """Students as shown in the page (anonymous ids, encoded features)."""
    return [{"i": i, "sid": s.sid, "slots": members(s.slots), "technical": s.technical,
             "speaking": s.speaking, "prefers_lead": s.prefers_lead, "can_lead": s.can_lead,
             "background": s.background, "background_name": ds.background_names[s.background],
             "reserved_outgoing": s.reserved_outgoing, "creative_analytical": s.creative_analytical,
             "interests": [n for j, n in enumerate(ds.interest_names) if s.interests >> j & 1]}
            for i, s in enumerate(ds.students)]


def stage_json(res: Result) -> dict:
    """The result of one algorithm for the page."""
    extra = dict(res.extra)
    trace = extra.pop("trace", None)
    return {"method": res.method, "cost": res.cost, "expanded": res.expanded,
            "successors_evaluated": res.successors_evaluated, "added_to_frontier": res.added_to_frontier,
            "seconds": res.seconds, "status": res.status,
            "optimal": res.optimal, "extra": extra, "trace": trace,
            "groups": [members(G) for G in res.groups]}


# --------------------------------------------------------------------- jobs
#: the run fields that hold the recorded searches of one start (sent on demand, see split_traces)
TRACE_KEYS = ("astar_trace", "hill_trace")
#: the algorithm a method starts with (progress line of the page)
FIRST_ALGORITHM = {"pipeline": "astar", "hill": "astar", "restricted": "astar", "astar": "exact", "dfbb": "bnb"}


class Job:
    """One background run: progress for /api/status, a stop flag for /api/stop."""

    ids = itertools.count(1)

    def __init__(self, req: dict):
        self.id = str(next(Job.ids))
        self.req = req
        self.stop = threading.Event()
        self.started = time.time()
        self.progress: dict = {"algorithm": FIRST_ALGORITHM.get(req.get("method", "pipeline"), "starting")}
        self.result: dict | None = None
        self.traces: dict[int, dict] = {}       # recorded searches of the other R_HC starts
        self.error: str | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            self.result = run_request(self.req, self, self.traces)
        except ValueError as e:  # input or settings that cannot work: a plain message for the page
            self.error = str(e)
        except Exception as e:  # report to the page instead of crashing the server
            traceback.print_exc()
            self.error = f"{type(e).__name__}: {e}"

    def status(self) -> dict:
        """State, progress and (when done) the result."""
        state = "error" if self.error else ("done" if self.result is not None else "running")
        out = {"job": self.id, "state": state, "elapsed": time.time() - self.started,
               "progress": self.progress, "stopping": self.stop.is_set()}
        if self.error:
            out["error"] = self.error
        if self.result is not None:
            out["result"] = self.result
        return out


JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()


def split_traces(runs: list[dict]) -> dict[int, dict]:
    """Remove the recorded searches from every R_HC start and return them by run: the page gets
    the start shown first inside the "astar" and "hill" stages, and loads another start only when
    it is chosen (GET /api/trace). Each run gets "traced": True when its searches were recorded."""
    out = {}
    for r in runs:
        r["traced"] = bool(r.get("astar_trace"))
        out[r["run"]] = {k: r.pop(k, None) for k in TRACE_KEYS}
    return out


def run_request(req: dict, job: Job | None = None, traces: dict | None = None) -> dict:
    """Run a method for the page and return result, stages and the traces of the start shown
    (JSON-safe). The traces of every R_HC start go to `traces` (by run), see split_traces."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        params = build_params(req.get("params", {}))
        ds = build_dataset(req.get("dataset", {}), params)
        sc = build_search(req.get("search", {}), ds.n)
        prob = Problem(ds, params, sc.bound)
        method = req.get("method", "pipeline")
        if method == "astar" and ds.n > EXACT_MAX_N:
            raise ValueError(f"exact A* is limited to {EXACT_MAX_N} students (this cohort has {ds.n}): "
                             "use the pipeline")
        tr = req.get("trace", {})

        def progress(d: dict) -> None:
            if job is not None:
                job.progress = {**job.progress, **clean(d)}

        res, stages = run_method(prob, method, sc, log=lambda *_: None, trace=True,
                                 astar_nodes=int(tr.get("astar_nodes", 12000)),
                                 bnb_nodes=int(tr.get("bnb_nodes", 6000)),
                                 should_stop=job.stop.is_set if job else None, progress=progress)
        warns = sorted({str(w.message) for w in caught})
    ds = prob.ds
    other = split_traces(stages.get("runs", []))
    if traces is not None:
        traces.update({r: clean(v) for r, v in other.items()})
    out = {"students": students_json(ds), "backgrounds": ds.background_names,
           "interests": ds.interest_names, "summary": data.describe(ds), "rho": ds.rho,
           "first_anchor": {"student": ds.order[0], "slots": popcount(ds.slots[ds.order[0]]),
                            "peers": popcount(ds.compat[ds.order[0]]), "rule": params.anchor},
           "params": dataclasses.asdict(params), "search": dataclasses.asdict(sc), "terms": list(cfg.TERMS),
           "slot_labels": [cfg.slot_label(b) for b in range(cfg.N_SLOTS)],
           "stages": {k: stage_json(v) for k, v in stages.items() if k not in ("runs", "notes")},
           "runs": stages.get("runs", []), "method": method, "job": job.id if job else None,
           "warnings": warns + stages.get("notes", []), "stopped": bool(job and job.stop.is_set())}
    out["result"] = {"method": res.method, "status": res.status, "cost": res.cost,
                     "optimal": res.optimal, "seconds": res.seconds,
                     "total_seconds": res.extra.get("total_seconds", res.seconds)}
    if res.groups:
        out["rows"] = evaluate.group_rows(prob, res.groups)
        out["hard_errors"] = evaluate.check_hard(prob, res.groups)
        out["validation"] = evaluate.validation(prob, res.groups)
        out["assignment_csv"] = evaluate.assignment_csv(prob, res.groups)
        out["baseline"] = evaluate.random_baseline(prob, evaluate.BASELINE_DRAWS, 0)
        out["heuristic_path"] = evaluate.heuristic_path(prob.with_bound("H"), res.groups)
    return clean(out)


# --------------------------------------------------------------------- HTTP
class Server(ThreadingHTTPServer):
    """The standard threading HTTP server with a longer listen queue: with the default of 5, a
    burst of requests (the page loading its fonts while it polls a run) was sometimes refused on
    Windows (ERR_CONNECTION_REFUSED)."""

    request_queue_size = 128
    # On Windows, SO_REUSEADDR lets a second server bind a port that is still in use, and the old server
    # keeps answering with old code; without it the second start fails with a clear message (see main).
    allow_reuse_address = os.name != "nt"


class Handler(BaseHTTPRequestHandler):
    """Static files from groupify/web and the JSON API."""

    def log_message(self, fmt: str, *args) -> None:
        """Silence the default per-request log."""
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _job(self) -> Job | None:
        q = parse_qs(urlparse(self.path).query)
        return JOBS.get((q.get("job") or [""])[0])

    def do_GET(self) -> None:
        """/api/config, /api/status and the static files."""
        url = urlparse(self.path)
        if url.path == "/api/config":
            return self._json(200, clean({
                "params": dataclasses.asdict(cfg.Params()), "search": dataclasses.asdict(cfg.SearchConfig()),
                "terms": list(cfg.TERMS), "cpu_count": default_workers(), "parallel_min_n": PARALLEL_MIN_N,
                "exact_max_n": EXACT_MAX_N, "omega_steps": list(OMEGA_STEPS),
                "survey_subset": SURVEY_SUBSET, "example": EXAMPLE,
                "csv": os.path.basename(DEFAULT_CSV["path"]) if DEFAULT_CSV["path"] else None,
                "survey_n": survey_size()}))
        if url.path == "/api/status":
            job = self._job()
            return self._json(200, job.status()) if job else self._json(404, {"error": "unknown job"})
        if url.path == "/api/trace":
            job = self._job()
            run = (parse_qs(url.query).get("run") or [""])[0]
            tr = job.traces.get(int(run)) if job and run.lstrip("-").isdigit() else None
            return self._json(200, tr) if tr else self._json(404, {"error": "unknown job or start"})
        name = "index.html" if url.path in ("/", "") else url.path.lstrip("/")
        path = os.path.normpath(os.path.join(WEB, name))
        if path.startswith(WEB + os.sep) and os.path.isfile(path):      # files under web/ only
            with open(path, "rb") as f:
                return self._send(200, f.read(), MIME.get(os.path.splitext(name)[1], "text/plain"))
        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        """/api/run and /api/stop."""
        url = urlparse(self.path)
        if url.path == "/api/stop":
            job = self._job()
            if not job:
                return self._json(404, {"error": "unknown job"})
            job.stop.set()
            return self._json(200, {"job": job.id, "stopping": True})
        if url.path != "/api/run":
            return self._send(404, b"not found", "text/plain")
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError as e:
            return self._json(400, {"error": f"bad request: {e}"})
        with JOBS_LOCK:
            if any(j.result is None and j.error is None for j in JOBS.values()):
                return self._json(409, {"error": "a run is already in progress: stop it or wait"})
            for old in [k for k, j in JOBS.items()][:-4]:      # keep the last few results
                JOBS.pop(old, None)
            job = Job(req)
            JOBS[job.id] = job
            job.thread.start()
        self._json(200, {"job": job.id})


def main() -> None:
    """Start the server (Ctrl+C to quit)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=None, help="survey CSV offered by default in the page")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    csv_path = args.csv or next((p for p in (os.path.join("data", "Survey_1.csv"),
                                             os.path.join(ROOT, "data", "Survey_1.csv"))
                                 if os.path.exists(p)), None)
    DEFAULT_CSV["path"] = os.path.abspath(csv_path) if csv_path else None
    try:
        srv = Server((args.host, args.port), Handler)
    except OSError:
        raise SystemExit(f"Port {args.port} is already in use, probably by a Groupify server that is still "
                         f"running. Close it (Ctrl+C in its window) or start this one with --port {args.port + 1}.")
    print(f"Groupify frontend on http://{args.host}:{args.port}   "
          f"(survey: {'found' if DEFAULT_CSV['path'] else 'none; upload one in the page'})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
