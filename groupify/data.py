"""Survey import: CSV -> Student records -> Dataset (bitmasks ready for search)."""
from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field

import pandas as pd

from . import config as cfg
from .bits import mask_of, popcount


@dataclass
class Student:
    """One survey answer after encoding into the features used by the cost."""

    sid: str                  # anonymous id, e.g. "S07"
    slots: int                # 21-bit mask of free time slots
    technical: int            # 1 if Python or data analysis
    speaking: int             # public speaking rating, 1..5
    prefers_lead: int         # 1 if "I like taking the lead"            (L_i)
    can_lead: int             # 1 if prefers OR is comfortable leading   (B_i)
    background: int           # index into Dataset.background_names
    reserved_outgoing: int    # 1..5
    creative_analytical: int  # 1..5
    interests: int            # bitmask over Dataset.interest_names
    meta: dict = field(default_factory=dict)   # raw values, only for reports


class Dataset:
    """Students plus every precomputed mask the search needs.

    `alpha` (α) defines the pairwise compatibility used by the structural check of H, `rho` (ρ)
    the "confident speaker" mask, and `anchor` the anchor order (see `anchor_key`).
    """

    def __init__(self, students: list[Student], background_names: list[str],
                 interest_names: list[str], alpha: int = 1, anchor: str = "rarity", rho: int = 4):
        self.students = students
        self.background_names = background_names
        self.interest_names = interest_names
        self.alpha, self.anchor_rule, self.rho = alpha, anchor, rho
        self.n = len(students)
        self.full_mask = (1 << self.n) - 1
        self.slots = [s.slots for s in students]

        idx = range(self.n)
        self.technical_mask = mask_of(i for i in idx if students[i].technical)
        self.confident_mask = mask_of(i for i in idx if students[i].speaking >= rho)
        self.prefers_lead_mask = mask_of(i for i in idx if students[i].prefers_lead)
        self.can_lead_mask = mask_of(i for i in idx if students[i].can_lead)
        self.rating_masks = {r: mask_of(i for i in idx if students[i].speaking == r)
                             for r in range(cfg.RATING_MIN, cfg.RATING_MAX + 1)}
        self.background_masks = [mask_of(i for i in idx if students[i].background == b)
                                 for b in range(len(background_names))]
        self.interest_masks = [mask_of(i for i in idx if students[i].interests >> j & 1)
                               for j in range(len(interest_names))]

        # compat[i] = students j != i sharing at least α slots with i (pairwise necessary condition)
        self.compat = [
            mask_of(j for j in idx if j != i and popcount(self.slots[i] & self.slots[j]) >= alpha)
            for i in idx
        ]
        self.order = sorted(idx, key=self.anchor_key)
        self.rank = [0] * self.n                     # rank[i] = position of student i in the anchor order
        for r, i in enumerate(self.order):
            self.rank[i] = r

    def rarity(self, i: int) -> int:
        """Rarity of student i's profile: the smallest cohort frequency among the scarce
        attributes the student holds (technical skills, leadership capacity); n + 1 if none."""
        s = self.students[i]
        held = [popcount(m) for m, has in ((self.technical_mask, s.technical),
                                           (self.can_lead_mask, s.can_lead)) if has]
        return min(held, default=self.n + 1)

    def anchor_key(self, i: int) -> tuple:
        """Sort key of the anchor order; the anchor a(R) is the first student of R in this order.

        "rarity" (default): fewest available slots |av_time_i|, ties broken by rarer
        profiles (smaller `rarity`), then by index.
        "peers" (optional): fewest compatible peers, then fewest slots, then index.
        """
        if self.anchor_rule == "peers":
            return popcount(self.compat[i]), popcount(self.slots[i]), i
        return popcount(self.slots[i]), self.rarity(i), i

    def label(self, i: int) -> str:
        """Anonymous id of student i (e.g. 'S07')."""
        return self.students[i].sid

    def subset(self, indices: list[int]) -> "Dataset":
        """New Dataset with only these students (re-indexed 0..m-1; bit patterns of slots are kept)."""
        keep = [Student(**{**self.students[i].__dict__}) for i in sorted(indices)]
        return Dataset(keep, self.background_names, self.interest_names,
                       self.alpha, self.anchor_rule, self.rho)

    def with_params(self, alpha: int, anchor: str, rho: int) -> "Dataset":
        """The same students, rebuilt for other α / anchor rule / ρ (returns self if unchanged)."""
        if (alpha, anchor, rho) == (self.alpha, self.anchor_rule, self.rho):
            return self
        return Dataset(self.students, self.background_names, self.interest_names, alpha, anchor, rho)


# ------------------------------------------------------------------ loading
def _norm(header: str) -> str:
    """Collapse whitespace (Google Forms headers contain double spaces and newlines)."""
    return " ".join(str(header).split())


def _split_multi(value) -> list[str]:
    """Split a multiple-choice answer ('a, b, c') into its options."""
    if pd.isna(value):
        return []
    return [t.strip() for t in str(value).split(",") if t.strip()]


def _rating(value, where: str, what: str, sid: str) -> int:
    """A 1-5 rating: a whole number from RATING_MIN to RATING_MAX, or the neutral 3 (with a
    warning) when it is missing. Anything else is rejected: P_speaking and P_personality are only
    in [0, 1], and H only a lower bound, for ratings on that scale."""
    if pd.isna(value):
        mid = (cfg.RATING_MIN + cfg.RATING_MAX) // 2
        warnings.warn(f"{sid}: missing '{what}', using neutral value {mid}")
        return mid
    try:
        x = float(str(value).strip())
    except ValueError:
        x = None
    if x is None or not x.is_integer() or not cfg.RATING_MIN <= x <= cfg.RATING_MAX:
        raise ValueError(f"{where}: {str(value).strip()!r} is not a rating from {cfg.RATING_MIN} to "
                         f"{cfg.RATING_MAX} (whole numbers only)")
    return int(x)


def load_survey(source: str, alpha: int = 1, anchor: str = "rarity",
                rho: int = 4, from_text: bool = False) -> Dataset:
    """Read the Google-Forms export (a path, or the CSV text itself) and build the Dataset.
    Input that cannot be used raises ValueError with a short message (row and column of a bad
    value, as numbered in a spreadsheet: the header is row 1)."""
    try:
        raw = pd.read_csv(io.StringIO(source) if from_text else source)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as e:
        raise ValueError(f"the file is not a readable CSV: the survey export is comma-separated, with one "
                         f"header row ({str(e).splitlines()[0]})") from None
    raw.columns = [_norm(c) for c in raw.columns]      # pandas already suffixes duplicates (".1")
    col = cfg.COLUMNS

    missing = [v for v in col.values() if v not in raw.columns]
    if len(missing) == len(col):
        raise ValueError("none of the survey columns was found: the file must be the survey export "
                         "(comma-separated, with the survey's header row)")
    if missing:
        raise ValueError("the CSV lacks the survey columns " + ", ".join(f"'{m}'" for m in missing))
    if raw.empty:
        raise ValueError("the CSV has no students (only a header row)")
    col_no = {c: k + 1 for k, c in enumerate(raw.columns)}

    avail_cols = [c for c in raw.columns if c.startswith(_norm(cfg.AVAIL_PREFIX))]
    day_of = {c: cfg.DAYS.index(c[c.index("[") + 1:c.index("]")]) for c in avail_cols}
    unknown: dict[str, int] = {}                       # availability answers that are not a part of day

    background_names: list[str] = []
    interest_names = sorted({t for v in raw[col["project_interests"]] for t in _split_multi(v)})

    students: list[Student] = []
    for row_no, r in raw.iterrows():
        sid = f"S{row_no + 1:02d}"

        slots = 0
        for c in avail_cols:
            for part in _split_multi(r[c]):
                if part in cfg.PARTS:
                    slots |= 1 << cfg.slot_bit(day_of[c], cfg.PARTS.index(part))
                else:
                    unknown[part] = unknown.get(part, 0) + 1

        skills = set(_split_multi(r[col["skills"]]))
        teamwork = _norm(r[col["teamwork"]]) if not pd.isna(r[col["teamwork"]]) else ""
        prefers = teamwork == cfg.PREFERS_LEAD_ANSWER
        comfortable = teamwork == cfg.COMFORTABLE_ANSWER

        raw_bg = _norm(r[col["background"]])
        group = cfg.BACKGROUND_GROUPS.get(raw_bg)
        if group is None:
            warnings.warn(f"{sid}: background '{raw_bg}' not in BACKGROUND_GROUPS -> 'Other'")
            group = "Other"
        if group not in background_names:
            background_names.append(group)

        interests = 0
        for t in _split_multi(r[col["project_interests"]]):
            interests |= 1 << interest_names.index(t)

        def rating(key: str) -> int:
            c = col[key]
            return _rating(r[c], f"row {row_no + 2}, column {col_no[c]} ({key})", key, sid)

        students.append(Student(
            sid=sid, slots=slots, technical=int(bool(skills & cfg.TECH_SKILLS)),
            speaking=rating("speaking"),
            prefers_lead=int(prefers), can_lead=int(prefers or comfortable),
            background=background_names.index(group),
            reserved_outgoing=rating("reserved_outgoing"),
            creative_analytical=rating("creative_analytical"),
            interests=interests,
            meta={
                "row": row_no + 2, "gender": r[col["gender"]], "age": r[col["age"]],
                "background": raw_bg, "master": r[col["master"]],
                "skills": ", ".join(sorted(skills)), "teamwork": teamwork,
                "works": r[col["works"]], "preference": r[col["preference"]],
            },
        ))

    if unknown:
        words = ", ".join(f"'{w}' ({k}x)" for w, k in sorted(unknown.items()))
        warnings.warn(f"availability answers that are not Morning, Afternoon or Evening were ignored: {words}")
    ds = Dataset(students, background_names, interest_names, alpha, anchor, rho)
    _sanity_report(ds)
    return ds


def _sanity_report(ds: Dataset) -> None:
    """Fail early on input that can never be grouped. Students with too few partners for the
    chosen α and group size are reported by Problem.infeasible_reason (it knows A and α)."""
    if ds.n < 2:
        raise ValueError(f"the CSV has only {ds.n} student: a group needs at least 2")
    dead = [s.sid for s in ds.students if popcount(s.slots) == 0]
    if dead and ds.alpha >= 1:
        raise ValueError(f"students with no free slot cannot be in any group: {', '.join(dead)}")


def describe(ds: Dataset) -> str:
    """Short summary of the loaded data (handy to sanity-check the import)."""
    hardest = ds.order[0]
    return "\n".join([
        f"{ds.n} students | technical={popcount(ds.technical_mask)} "
        f"confident speakers(>={ds.rho})={popcount(ds.confident_mask)} "
        f"prefer to lead={popcount(ds.prefers_lead_mask)} can lead={popcount(ds.can_lead_mask)}",
        "backgrounds: " + ", ".join(f"{n}={popcount(m)}"
                                    for n, m in zip(ds.background_names, ds.background_masks)),
        "interests:   " + ", ".join(f"{n}={popcount(m)}"
                                    for n, m in zip(ds.interest_names, ds.interest_masks)),
        f"free slots per student: min={min(popcount(a) for a in ds.slots)} "
        f"max={max(popcount(a) for a in ds.slots)}",
        f"anchor (hardest student): {ds.label(hardest)} "
        f"({popcount(ds.slots[hardest])} slots, {popcount(ds.compat[hardest])} compatible peers)",
    ])
