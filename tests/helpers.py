"""Shared test helpers: brute force, a literal reference DFS-BB and hand-made datasets.

Run the tests from the project root:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from groupify import config as cfg  # noqa: E402
from groupify.bits import members, popcount  # noqa: E402
from groupify.data import Dataset, Student  # noqa: E402
from groupify.problem import INF, Problem  # noqa: E402
from groupify.search import successors_reference  # noqa: E402

SMALL = cfg.Params(A=3, B=4)                 # N = 10..14 -> several group-size patterns
FIXED = cfg.Params(A=3, B=4, K=3)            # optional: exactly 3 groups

_DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "Survey_1.csv")
SURVEY_CSV = os.environ.get("GROUPIFY_CSV") or (_DEFAULT_CSV if os.path.exists(_DEFAULT_CSV) else None)


def brute_force(prob: Problem):
    """opt(s): exact optimal cost-to-go of state s by exhaustive recursion (tiny N only).

    Independent of the anchor rule: the group of the lowest-index remaining student is chosen."""
    memo: dict[int, float] = {}

    def opt(s: int) -> float:
        R = prob.R_of(s)
        if R == 0:
            return 0.0 if prob.groups_left(s) == 0 else INF
        if s in memo:
            return memo[s]
        a = members(R)[0]
        rest = [j for j in members(R) if j != a]
        n, k_left = popcount(R), prob.groups_left(s)
        best = INF

        def go(G: int, size: int, start: int) -> None:
            nonlocal best
            if (size >= prob.p.A and prob.is_valid_group(G)
                    and prob.remainder_ok(n - size, k_left - 1)):
                best = min(best, prob.cost(G) + opt(prob.pack(R ^ G, k_left - 1)))
            if size == prob.p.B:
                return
            for idx in range(start, len(rest)):
                go(G | 1 << rest[idx], size + 1, idx + 1)

        go(1 << a, 1, 0)
        memo[s] = best
        return best

    return opt


def dfbb_reference(prob: Problem, ub: float = INF) -> tuple[float, list[int]]:
    """Plain DFS-BB without any optimisation (the reference for tests/test_speed.py): prune when
    g + H >= UB, children ordered by c(G) + H(R \\ G), plain recursive successor function."""
    best = [ub, []]

    def rec(s: int, g: float, path: list[int]) -> None:
        if prob.R_of(s) == 0:
            if g < best[0]:
                best[0], best[1] = g, list(path)
            return
        if g + prob.h(s) >= best[0]:
            return
        kids = sorted(((c + prob.h(s2), G, c, s2) for G, c, s2 in successors_reference(prob, s)),
                      key=lambda k: (k[0], k[1]))
        for key, G, c, s2 in kids:
            if key == INF:
                continue
            path.append(G)
            rec(s2, g + c, path)
            path.pop()

    rec(prob.start_state(), 0.0, [])
    return best[0], best[1]


def student(sid: str, slots: list[int], technical=1, speaking=3, prefers_lead=0, can_lead=0,
            background=0, ro=3, ca=3, interests=0) -> Student:
    """Hand-made student (slots given as a list of slot bits)."""
    return Student(sid=sid, slots=sum(1 << b for b in slots), technical=technical, speaking=speaking,
                   prefers_lead=prefers_lead, can_lead=can_lead or prefers_lead, background=background,
                   reserved_outgoing=ro, creative_analytical=ca, interests=interests, meta={})


def dataset(students: list[Student], n_bg: int = 3, n_int: int = 3, **kw) -> Dataset:
    """Dataset over hand-made students."""
    return Dataset(students, [f"bg{b}" for b in range(n_bg)], [f"topic{t}" for t in range(n_int)], **kw)


def survey_csv(n: int, seed: int = 0) -> tuple[list[str], list[list[str]]]:
    """A made-up survey export with the real column headers (no real answers): (header, rows).
    Write it with `csv_text`. Every student is free on Monday morning, so groups always exist."""
    import random
    rng = random.Random(seed)
    col = cfg.COLUMNS
    days = [f"{cfg.AVAIL_PREFIX}{d}]" for d in cfg.DAYS]
    header = (["Timestamp"] + [col[k] for k in ("gender", "age", "background", "master", "works", "skills")]
              + [col["reserved_outgoing"], col["reserved_outgoing"]]      # the survey repeats this header
              + [col[k] for k in ("speaking", "teamwork", "preference", "project_interests")] + days)
    rows = []
    for _ in range(n):
        avail = [", ".join(p for p in cfg.PARTS if (k == 0 and p == "Morning") or rng.random() < 0.4)
                 for k in range(len(days))]
        rows.append(["2026-01-01", "-", "25", rng.choice(sorted(cfg.BACKGROUND_GROUPS)), "-", "No",
                     rng.choice(["Python", "R", "Python, R"]), str(rng.randint(1, 5)), str(rng.randint(1, 5)),
                     str(rng.randint(1, 5)), rng.choice([cfg.PREFERS_LEAD_ANSWER, cfg.COMFORTABLE_ANSWER, "-"]),
                     "Random", rng.choice(["Genomics", "Imaging", ""])] + avail)
    return header, rows


def csv_text(header: list[str], rows: list[list[str]], delimiter: str = ",") -> str:
    """CSV text of a header and rows (quoted as Google Forms does)."""
    import csv
    import io
    f = io.StringIO()
    w = csv.writer(f, delimiter=delimiter, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return f.getvalue()
