"""The optimisation problem: group cost c(G), size rules and the heuristic H(R).

A *state* is the set R of students still without a group (a bitmask). With the optional
"fixed K" the state also carries how many groups are still to be formed; both are packed
into one int:  state = R | (groups_left << N).
c(G) = Σ_j w_j·P_j(G) with seven penalties P_j(G) in [0, 1] (Problem.terms); the heuristic H(R) is
an admissible lower bound on the cost of grouping R (Problem.h_parts):

    S(R)       = Σ_{i∈R} share_i, share_i = cheapest share c(G)/|G| of student i over the valid
                 groups it can join;   S_IP(R) = the same with the interest and personality terms only
    H_count(R) = h_tech + h_speak (tight, with r_low) + h_lead + h_background + h_availability + S_IP(R)
    H(R)       = max(H_count(R), S(R))

The experimental bound "counting" uses the five counting terms only (h_speak without r_low, no
S_IP and no S).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

import math

from . import config as cfg
from .bits import members, popcount
from .config import TERMS, Params
from .data import Dataset

INF = float("inf")
#: Grid of the per-student shares share_i (of S and S_IP): values are rounded *down* to multiples of
#: 2**-SHARE_BITS, so every sum of shares is exact in floating point and the incremental sums
#: (S(R \ G) = S(R) − Σ_{i∈G} share_i, groups.py and dfbb.py) equal the direct sums bit for bit.
SHARE_BITS = 30
#: Maximum number of cached H values (the cache is cleared when full).
H_CACHE_MAX = 2_000_000


def add_lr(values: Iterable[float]) -> float:
    """Plain left-to-right float sum. Python >= 3.12's sum() compensates rounding, which
    would make costs differ in the last bit from the vectorised (numpy) computations."""
    total = 0.0
    for v in values:
        total += v
    return total


def _check_bound(bound: str) -> None:
    if bound not in cfg.BOUNDS:
        raise ValueError(f"bound must be one of {', '.join(map(repr, cfg.BOUNDS))}")


if TYPE_CHECKING:
    from .groups import GroupTable


class Problem:
    """Cost function, hard-constraint checks and heuristic for one dataset and one Params.

    bound: "H"        = H(R) = max(H_count(R), S(R)) (see the module docstring and `ensure_shares`);
           "counting" = the five counting terms only (experimental).
           Both are admissible and include the structural checks; H >= counting terms only.
    use_table: build the precomputed group table (N <= 64). Results are identical either way.
    """

    def __init__(self, ds: Dataset, params: Params, bound: str = "H", use_table: bool = True):
        _check_bound(bound)
        self.ds = ds.with_params(params.alpha, params.anchor, params.rho)
        self.p = params
        self.bound = bound
        self.fixed_k = params.K is not None
        self._cost: dict[int, float] = {}
        self._h: dict[int, float] = {}
        self._share: list[float] | None = None          # share_i of every student (terms of S)
        self._share_IP: list[float] | None = None       # the same, interest + personality only (S_IP)
        self.share_info: dict = {}
        self.use_table = use_table                         # False = plain reference path (tests)
        self._table = None
        self._valid: dict[int, float] | None = None
        ds, p = self.ds, params
        self._lo = cfg.RATING_MIN
        # d_i of the availability bound, and the students with d_i > 0 sorted by d_i descending
        self.d = [max(0, p.tau - popcount(ds.slots[i])) / (p.tau - p.alpha) for i in range(ds.n)]
        self.low = sorted((i for i in range(ds.n) if self.d[i] > 0), key=lambda i: (-self.d[i], i))
        # structural check: only students whose degree can have dropped below A-1 need a test
        self.degree = [popcount(c) for c in ds.compat]
        self._by_degree = sorted(range(ds.n), key=lambda i: (self.degree[i], i))

    # ------------------------------------------------------------ state packing
    def start_state(self) -> int:
        """Root state: every student unassigned (and K groups to form with fixed K)."""
        return self.pack(self.ds.full_mask, self.p.K)

    def pack(self, R: int, groups_left: int | None) -> int:
        """Encode (R, groups still to form) as one int; just R when K is free."""
        return R | ((groups_left or 0) << self.ds.n) if self.fixed_k else R

    def R_of(self, s: int) -> int:
        """Set R of unassigned students of a state."""
        return s & self.ds.full_mask

    def groups_left(self, s: int) -> int:
        """Groups still to form (fixed K only; 0 when K is free)."""
        return s >> self.ds.n if self.fixed_k else 0

    # -------------------------------------------------------------- group counts
    def ks(self, n: int, groups_left: int = 0) -> range:
        """𝒦(n) = {k : A·k <= n <= B·k}: numbers of groups n students can still form."""
        p = self.p
        if self.fixed_k:
            ok = groups_left * p.A <= n <= groups_left * p.B
            return range(groups_left, groups_left + 1) if ok else range(0)
        return range(-(-n // p.B), n // p.A + 1)

    def remainder_ok(self, n_rest: int, groups_after: int = 0) -> bool:
        """Partitionable remainder: n' students can still be split into valid groups."""
        return len(self.ks(n_rest, groups_after)) > 0

    def k_lo(self, s: int) -> int:
        """Minimum number of groups still to be formed from state s."""
        if self.fixed_k:
            return self.groups_left(s)
        return -(-popcount(self.R_of(s)) // self.p.B)

    # ------------------------------------------------------------- group level
    def common(self, G: int) -> int:
        """Mask of the slots free for every member of G."""
        c = -1
        for i in members(G):
            c &= self.ds.slots[i]
        return c if G else 0

    def is_valid_group(self, G: int) -> bool:
        """Hard constraints of one group: A <= |G| <= B and >= α common slots."""
        return (self.p.A <= popcount(G) <= self.p.B
                and popcount(self.common(G)) >= self.p.alpha)

    def terms(self, G: int) -> dict[str, float]:
        """Unweighted penalties P_j(G), each in [0, 1] for a valid group."""
        ds, p = self.ds, self.p
        idx = members(G)
        n = len(idx)
        T = popcount(G & ds.technical_mask)
        L = popcount(G & ds.prefers_lead_mask)
        B_G = popcount(G & ds.can_lead_mask)
        D = sum(1 for b in ds.background_masks if G & b)
        top_interest = max((popcount(G & m) for m in ds.interest_masks), default=0)
        best_rating = max(ds.students[i].speaking for i in idx)

        def var(vals):                                    # population variance
            mu = sum(vals) / len(vals)
            return sum(v * v for v in vals) / len(vals) - mu * mu

        var_x = var([ds.students[i].reserved_outgoing for i in idx])
        var_y = var([ds.students[i].creative_analytical for i in idx])
        v_max = (cfg.RATING_MAX - cfg.RATING_MIN) ** 2 * (n * n // 4) / (n * n)   # 16·⌊n²/4⌋/n²
        shared = popcount(self.common(G))
        return {
            "technical": max(0, p.m - T) / p.m,
            "speaking": max(0, p.rho - best_rating) / (p.rho - self._lo),
            "leadership": max(0, L - 1) / (n - 1) + (1 if B_G == 0 else 0),
            "background": (n - D) / (n - 1),
            "interest": 1 - top_interest / n,
            "personality": 1 - (var_x + var_y) / (2 * v_max),
            "availability": max(0, p.tau - shared) / (p.tau - p.alpha),
        }

    def weighted_terms(self, G: int) -> dict[str, float]:
        """w_j · P_j(G) for every soft criterion."""
        w = self.p.weights
        return {t: w[t] * v for t, v in self.terms(G).items()}

    def cost(self, G: int) -> float:
        """c(G) = Σ_j w_j·P_j(G) (cached). Callers only pass valid groups."""
        c = self._cost.get(G)
        if c is None:
            c = self._cost[G] = add_lr(self.weighted_terms(G).values())
        return c

    def total_cost(self, groups: Iterable[int]) -> float:
        """C(𝒫) = Σ c(G), added left to right in the given order (as the searches accumulate g)."""
        return add_lr(self.cost(G) for G in groups)

    # --------------------------------------------------- heuristic components
    def leadership_bound(self, n: int, L: int, B_R: int, groups_left: int = 0) -> float:
        """h_lead = w·min_{k∈𝒦(n)} [max(0, L_R − k)/(B − 1) + max(0, k − B_R)] (INF if 𝒦 empty)."""
        F = self.ks(n, groups_left)
        if len(F) == 0:
            return INF
        return self.p.w_leadership * min(max(0, L - k) / (self.p.B - 1) + max(0, k - B_R) for k in F)

    def availability_sum(self, low_in_R: list[int]) -> float:
        """d_(1) + d_(B+1) + d_(2B+1) + … over the students with d_i > 0 (given sorted by d desc)."""
        total = 0.0
        for rank, i in enumerate(low_in_R):
            if rank % self.p.B == 0:
                total += self.d[i]
        return total

    def structurally_dead(self, R: int) -> bool:
        """True if some student of R has fewer than A − 1 partners in R sharing >= α slots.

        deg_R(i) >= deg_S(i) − (N − |R|), so students with a large full degree cannot fail;
        the loop stops at the first such student (identical result to testing everyone)."""
        ds, need = self.ds, self.p.A - 1
        removed = ds.n - popcount(R)
        for i in self._by_degree:
            if self.degree[i] - removed >= need:
                return False
            if R >> i & 1 and popcount(ds.compat[i] & R) < need:
                return True
        return False

    def infeasible_reason(self) -> str | None:
        """Why no valid partition can exist at all, in plain words (None if one may exist).

        These are exactly the cases where H = ∞ at the root, for either bound: no valid number of
        groups, a student with fewer than A − 1 partners sharing >= α slots (structural check), or
        a student in no valid group (H)."""
        ds, p, n = self.ds, self.p, self.ds.n
        sizes = f"{p.A}" if p.A == p.B else f"{p.A} to {p.B}"
        if not self.remainder_ok(n, p.K or 0):
            k = f"{p.K} groups" if self.fixed_k else "groups"
            return f"no valid partition exists: {n} students cannot be split into {k} of {sizes} students"

        def who(ids: list[int]) -> str:
            names = [ds.label(i) for i in ids]
            return ", ".join(names) if len(names) <= 5 else f"{', '.join(names[:5])} and {len(names) - 5} others"
        alone = [i for i in range(n) if self.degree[i] < p.A - 1]
        if alone:
            one = len(alone) == 1
            return (f"no valid partition exists: {len(alone)} of the {n} students ({who(alone)}) "
                    f"{'shares' if one else 'share'} at least α = {p.alpha} free slots with fewer than {p.A - 1} "
                    f"other students, so no valid group can hold {'this student' if one else 'them'}")
        table = self.table()
        if table is not None:
            covered = 0
            for G in table.mask.tolist():
                covered |= G
            none = [i for i in range(n) if not covered >> i & 1]
            if none:
                return (f"no valid partition exists: no group of {sizes} students that shares at least "
                        f"α = {p.alpha} free slots contains {who(none)}")
        return None

    # ---------------------------------------------------------------- heuristic
    def h(self, s: int) -> float:
        """H(s) for the chosen bound (cached; INF = provably no completion)."""
        v = self._h.get(s)
        if v is None:
            if len(self._h) >= H_CACHE_MAX:                # memory guard (no effect on results)
                self._h.clear()
            parts = self.h_parts(s)
            v = self._h[s] = INF if parts is None else parts["h"]
        return v

    def h_parts(self, s: int) -> dict | None:
        """Components of H for state s, or None if H = ∞ (𝒦(n) empty or structural dead end).

        Keys: the five counting terms (technical, speaking, leadership, background, availability)
        and "counting", their sum; with H also "S_IP", "H_count" = counting + S_IP, "S", and
        "chosen" ("H_count" or "S", the larger); "h" is the bound itself. This is the plain
        reference computation (direct sums over R); groups.py and dfbb.py compute the same
        values incrementally.
        """
        ds, p, w = self.ds, self.p, self.p.weights
        R = self.R_of(s)
        zero = {"h": 0.0, "k_range": (0, 0), "technical": 0.0, "speaking": 0.0, "leadership": 0.0,
                "background": 0.0, "availability": 0.0, "counting": 0.0,
                "S_IP": 0.0, "H_count": 0.0, "S": 0.0, "chosen": "goal"}
        if R == 0:
            return zero
        n = popcount(R)
        F = self.ks(n, self.groups_left(s))
        if len(F) == 0 or self.structurally_dead(R):
            return None
        k_low, k_high = F.start, F.stop - 1
        T_R = popcount(R & ds.technical_mask)
        Q_R = popcount(R & ds.confident_mask)
        L_R = popcount(R & ds.prefers_lead_mask)
        B_R = popcount(R & ds.can_lead_mask)

        technical = w["technical"] * max(0, p.m * k_low - T_R) / p.m
        if self.bound == "H":
            speaking = self._speaking_tight(R, k_low, Q_R)
        else:
            speaking = w["speaking"] * max(0, k_low - Q_R) / (p.rho - self._lo)
        leadership = self.leadership_bound(n, L_R, B_R, self.groups_left(s))
        background = w["background"] * max(
            0, n - sum(min(popcount(R & b), k_high) for b in ds.background_masks)) / (p.B - 1)
        availability = w["availability"] * self.availability_sum([i for i in self.low if R >> i & 1])

        counting = technical + speaking + leadership + background + availability
        out = {"k_range": (k_low, k_high), "technical": technical, "speaking": speaking,
               "leadership": leadership, "background": background, "availability": availability,
               "counting": counting, "chosen": "counting"}
        h = counting
        if self.bound == "H":
            self.ensure_shares()
            idx = members(R)
            S = sum(self._share[i] for i in idx)
            S_IP = sum(self._share_IP[i] for i in idx)
            if S == INF:
                return None                                  # some student has no valid group
            H_count = counting + S_IP
            out["S_IP"], out["H_count"], out["S"] = S_IP, H_count, S
            if H_count >= S:                                 # H = max(H_count, S)
                h, out["chosen"] = H_count, "H_count"
            else:
                h, out["chosen"] = S, "S"
        out["h"] = h
        return out

    # ------------------------------------------------------- terms of H only
    def _speaking_tight(self, R: int, k_low: int, Q_R: int) -> float:
        """h_speak of H (tight version): a group with no confident speaker has best rating <= r_low
        (the highest rating below ρ present in R), so it pays at least (ρ − r_low)/(ρ − 1) instead
        of 1/(ρ − 1)."""
        p = self.p
        if k_low <= Q_R:
            return 0.0
        r_low = next((r for r in range(p.rho - 1, self._lo - 1, -1)
                      if R & self.ds.rating_masks[r]), self._lo)
        return p.w_speaking * (k_low - Q_R) * (p.rho - r_low) / (p.rho - self._lo)

    def ensure_shares(self) -> None:
        """The shares of S and S_IP: for every student i, share_i = the smallest c(G)/|G| over all
        valid groups G containing i (and the same for the interest + personality part only).

        Lower bound: for any set of valid groups covering R,
            Σ_G c(G) = Σ_{i∈R} c(G_i)/|G_i| >= Σ_{i∈R} share_i = S(R) .
        Shares are rounded down to a 2**-SHARE_BITS grid (still lower bounds, exact sums).
        """
        if self._share is not None:
            return
        table = self.table()
        if table is not None:
            self._share, self._share_IP = table.shares_from_groups()
            self.share_info = {"valid_groups": table.count}
            return
        n, p = self.ds.n, self.p                           # N > 64: plain recursion
        m_all, m_ip = [INF] * n, [INF] * n
        count = 0

        def rec(G: int, size: int, common: int, start: int) -> None:
            nonlocal count
            if size >= p.A:
                count += 1
                wt = self.weighted_terms(G)
                tot = add_lr(wt.values()) / size
                ip = (wt["interest"] + wt["personality"]) / size
                for i in members(G):
                    m_all[i], m_ip[i] = min(m_all[i], tot), min(m_ip[i], ip)
            if size == p.B:
                return
            for j in range(start, n):
                c2 = common & self.ds.slots[j]
                if popcount(c2) >= p.alpha:
                    rec(G | 1 << j, size + 1, c2, j + 1)

        for i in range(n):
            rec(1 << i, 1, self.ds.slots[i], i + 1)
        scale = float(1 << SHARE_BITS)
        down = lambda v: v if v == INF else math.floor(v * scale) / scale   # noqa: E731
        self._share, self._share_IP = [down(v) for v in m_all], [down(v) for v in m_ip]
        self.share_info = {"valid_groups": count}

    # ------------------------------------------------------------ group table
    def table(self, workers: int = 1) -> GroupTable | None:
        """The precomputed GroupTable (built on first use; None if N > 64)."""
        if self._table is None and self.ds.n <= 64 and self.use_table:
            from .groups import GroupTable                 # local import: groups imports problem
            self._table = GroupTable(self, workers)
            self._valid = dict(zip(self._table.mask.tolist(), self._table.cost.tolist()))
            self._cost.update(self._valid)
        return self._table

    def valid_cost(self, G: int) -> float | None:
        """c(G) if G satisfies the hard constraints of one group, else None."""
        if self._valid is not None or self.table() is not None:
            return self._valid.get(G)
        return self.cost(G) if self.is_valid_group(G) else None

    def with_bound(self, bound: str) -> "Problem":
        """The same problem with another heuristic bound, sharing the group table and costs."""
        if bound == self.bound:
            return self
        _check_bound(bound)
        self.table()
        other = Problem.__new__(Problem)
        other.__dict__.update(self.__dict__)
        other.bound, other._h = bound, {}
        return other

    def shares(self) -> tuple[list[float], list[float]]:
        """(share_i, share_IP,i) per student: the terms of S and S_IP."""
        self.ensure_shares()
        return self._share, self._share_IP
