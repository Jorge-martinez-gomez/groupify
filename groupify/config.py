"""Central configuration: survey encoding, cost weights and search settings.

Everything that is a *modelling decision* (weights, group sizes, targets, how the
backgrounds are merged...) lives here, so it can be tuned without touching the
algorithms. Names follow the usual symbols (A, B, α, τ, ρ, ω, M, R_HC, I_max).
"""
from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------- time slots
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PARTS = ["Morning", "Afternoon", "Evening"]
N_SLOTS = len(DAYS) * len(PARTS)  # 21


def slot_bit(day: int, part: int) -> int:
    """Bit index of a (day, part-of-day) slot in the 21-bit availability mask."""
    return day * len(PARTS) + part


def slot_label(bit: int) -> str:
    """Human-readable label of a slot bit, e.g. 'Mon Morning'."""
    return f"{DAYS[bit // len(PARTS)][:3]} {PARTS[bit % len(PARTS)]}"


# ------------------------------------------------------------ survey columns
# Logical name -> header text AFTER whitespace normalisation (strip + collapse).
# The two personality questions share the header "What describes you best?";
# pandas renames the second one "What describes you best?.1".
COLUMNS = {
    "gender": "Gender",
    "age": "Age",
    "background": "Background (Choose what suits you the best)",
    "master": "Master - current studies",
    "works": "Do you work besides your studies?",
    "skills": "Technical skills (Choose as many as you have)",
    "reserved_outgoing": "What describes you best?",         # 1 = reserved ... 5 = outgoing (assumed)
    "creative_analytical": "What describes you best?.1",     # 1 = creative ... 5 = analytical (assumed)
    "speaking": "Public speaking: How comfortable are you with presenting in front of others?",
    "teamwork": "Teamwork preference",
    "preference": "What do you prefer?",
    "project_interests": "Interests you may have for the project",
}
AVAIL_PREFIX = "Availability (approximation) ["

# ------------------------------------------------------------ feature rules
TECH_SKILLS = {"Python", "Data analysis and visualization"}  # technical = has any of these
PREFERS_LEAD_ANSWER = "I like taking the lead"
COMFORTABLE_ANSWER = "I am comfortable leading when needed"
RATING_MIN, RATING_MAX = 1, 5                                 # scale of every 1-5 question

# 16 raw backgrounds are too sparse for a diversity term, so they are merged.
# Unknown values fall into "Other" (a warning is printed).
BACKGROUND_GROUPS = {
    "Biomedical Engineering": "Biomedical",
    "Biomedical science": "Biomedical",
    "Biology": "Life sciences",
    "Biochemistry": "Life sciences",
    "Computational Biotechnology": "Life sciences",
    "Chemistry": "Life sciences",
    "Mechanical/Electrical Engineering": "Engineering",
    "Mathematics": "Math & physics",
    "Physics": "Math & physics",
    "Computer/Data Science": "Computing & AI",
    "AI": "Computing & AI",
    "AI and Neuroscience": "Computing & AI",
    "Bioinformatics": "Computing & AI",
    "Medicine": "Health & medicine",
    "Physical therapy": "Health & medicine",
    "Digital technologies of health": "Health & medicine",
}

TERMS = ("technical", "speaking", "leadership", "background",
         "interest", "personality", "availability")

#: anchor rules (Params.anchor) and heuristic bounds (Problem, SearchConfig.bound / astar_bound):
#: "H" = H(R) = max(H_count(R), S(R)), the default everywhere; "counting" = the five counting terms
#: only (experimental: kept for the benchmark and to show why the bounds matter)
ANCHORS = ("rarity", "peers")
BOUNDS = ("H", "counting")


# ------------------------------------------------------------- problem params
#: Default ω for restricted A* (f_ω = g + ω·H). Restricted A* needs ω > 1; the value was chosen
#: by measurement on the survey, and the R_HC runs vary it from 2 to 6 (pipeline.OMEGA_STEPS).
DEFAULT_OMEGA = 3.0


@dataclass(frozen=True)
class Params:
    """The optimisation problem: hard constraints and cost.

    Fields marked "optional" change the problem and are off by default.
    """
    # hard constraints
    A: int = 4                      # minimum number of students per group
    B: int = 5                      # maximum number of students per group
    alpha: int = 1                  # α: required minimum number of common available slots
    # soft-constraint targets
    tau: int = 4                    # τ: preferred number of common slots
    rho: int = 4                    # ρ: target public-speaking rating (1-5 scale)
    m: int = 1                      # desired minimum number of technical students per group
    # weights w_j of the soft criteria
    w_technical: float = 2.0
    w_speaking: float = 2.0
    w_leadership: float = 2.0
    w_background: float = 1.0
    w_interest: float = 0.5
    w_personality: float = 1.0
    w_availability: float = 3.0
    # anchor rule: "rarity" = fewest free slots, then rarer profile; "peers" (optional) = fewest
    # compatible peers
    anchor: str = "rarity"
    # optional (off by default)
    K: int | None = None            # fix the number of groups (None = free)

    def __post_init__(self) -> None:
        if not 2 <= self.A <= self.B:
            raise ValueError("group sizes must satisfy 2 <= A <= B")
        if self.alpha < 0:
            raise ValueError("α must be >= 0")
        if self.tau <= self.alpha:
            raise ValueError("τ must be > α (P_availability divides by τ - α)")
        if not RATING_MIN < self.rho <= RATING_MAX:
            raise ValueError(f"ρ must be in ({RATING_MIN}, {RATING_MAX}] (P_speak divides by ρ - 1)")
        if self.m < 1:
            raise ValueError("m must be >= 1 (P_tech divides by m)")
        if any(w < 0 for w in self.weights.values()):
            raise ValueError("weights must be >= 0")
        if self.K is not None and self.K < 1:
            raise ValueError("K must be >= 1")
        if self.anchor not in ANCHORS:
            raise ValueError(f"anchor must be one of {', '.join(map(repr, ANCHORS))}")

    @property
    def weights(self) -> dict[str, float]:
        """Weight w_j of every soft criterion, keyed by term name."""
        return {t: getattr(self, f"w_{t}") for t in TERMS}


# ------------------------------------------------------------- search settings
@dataclass(frozen=True)
class SearchConfig:
    """Settings of restricted A*, hill climbing and DFS-BB.

    Restricted A* (inside f_ω) and DFS-BB both use the heuristic H (`astar_bound`, `bound`). With
    "counting" (the five counting terms only) restricted A* finds no partition on the survey for any
    ω from 1.5 to 1000, because that bound is close to 0 once the students with little availability
    are placed. Restricted A* is limited by expansions, not by time, so its result is the same on
    every computer; only a large safety time limit remains. Fields marked "optional" are off by
    default.
    """
    # Restricted A*
    omega: float = DEFAULT_OMEGA         # ω: heuristic inflation in f_ω = g + ω·H
    top_m: int | None = 30               # M: successors kept per expansion (None = all)
    astar_expansions: int | None = 150_000   # expansion budget of each restricted-A* run (None = no
                                         # budget); a run that reaches it is skipped. ω = 2 needs
                                         # 72,663 expansions on the survey, so this is about 2x that
    safety_time: float | None = 600.0    # safety limit in wall-clock seconds for all restricted-A*
                                         # runs together (exact A*: for its one run). Not meant to be
                                         # reached; when it is, the result may depend on the computer,
                                         # and this is reported (None = no limit)
    astar_bound: str = "H"               # heuristic inside f_ω: "H"; with "counting" restricted A*
                                         # finds no partition on the survey
    # Hill climbing
    r_hc: int = 8                        # R_HC: number of distinct starting partitions
    i_max: int = 1000                    # I_max: maximum improving swaps per run
    # DFS branch & bound
    bb_time: float | None = 60.0         # seconds (None = run to completion -> proven optimum)
    bound: str = "H"                     # heuristic of DFS-BB: "H"; "counting" = five counting terms only
    transposition: bool = True           # skip states already searched with a lower or equal g
                                         # (never changes the result, tests/test_speed.py)
    max_seen: int = 2_000_000            # memory cap of the transposition table
    # general
    workers: int = 1                     # processes for R_HC runs and DFS-BB (1 = sequential)
    seed: int = 0
    # optional (off by default)
    guide: float | str | None = None     # adds guide·k_low to H in A* (not admissible)
    pool: int | None = None              # candidate students per group (loses optimality)
    hc_moves: bool = False               # hill climbing also moves single students between groups
    hc_kicks: int = 0                    # random-kick restarts after the R_HC runs

    def __post_init__(self) -> None:
        if self.top_m is not None and self.top_m < 1:
            raise ValueError("M (children kept per expansion) must be >= 1")
        if self.astar_expansions is not None and self.astar_expansions < 1:
            raise ValueError("the restricted-A* expansion budget must be >= 1")
        if self.r_hc < 1:
            raise ValueError("R_HC (number of starting partitions) must be >= 1")
        # ω > 1 is checked where restricted A* is run (pipeline.check): exact A* uses ω = 1
