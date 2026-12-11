"""Precomputed valid groups (the successor function), indexed by anchor.

Every valid group G (A <= |G| <= B, at least α common slots) is enumerated once, with its cost
c(G) and the counts the heuristic needs. A group is stored under its *anchor*: the member that
comes first in the anchor order. In state R the anchor a(R) is the first student of R in that
order, so the successors of R are exactly the stored groups of a(R) with G ⊆ R and a
partitionable remainder. They are found by bitmask filtering (numpy uint64, N <= 64).

`child_bounds` evaluates H(R \\ G) for all children of a state at once. It performs the same
floating-point operations, in the same order, as `Problem.h_parts`, so both give identical
values (tested). Costs are computed the same way as `Problem.terms` (tested to be identical).
"""
from __future__ import annotations

import bisect

import numpy as np

from . import config as cfg
from .bits import popcount
from .problem import INF, SHARE_BITS, Problem

MAX_N = 64           # bitmasks are uint64
MAX_LOW_TABLE = 16   # availability bound tabulated for up to 2**16 subsets of low-slot students


# ------------------------------------------------------------------ enumeration
def _enumerate_positions(slots_pos: np.ndarray, A: int, B: int, alpha: int,
                         anchors: list[int]) -> list[np.ndarray]:
    """Valid groups as rows of anchor-order positions (r0 < r1 < ...), for the given anchor
    positions r0. Returns one array per size A..B, shape (count, size)."""
    n = len(slots_pos)
    rows = np.array(anchors, dtype=np.int64).reshape(-1, 1)
    common = slots_pos[rows[:, 0]]
    keep = np.bitwise_count(common) >= alpha
    rows, common = rows[keep], common[keep]
    out = []
    for size in range(1, B + 1):
        if size >= A:
            out.append(rows)
        if size == B or len(rows) == 0:
            continue
        new_rows, new_common = [], []
        last = rows[:, -1]
        for r in range(1, n):
            sel = np.flatnonzero(last < r)
            if len(sel) == 0:
                continue
            c2 = common[sel] & slots_pos[r]
            ok = np.bitwise_count(c2) >= alpha
            if ok.any():
                sel = sel[ok]
                new_rows.append(np.hstack([rows[sel], np.full((len(sel), 1), r, dtype=np.int64)]))
                new_common.append(c2[ok])
        if not new_rows:
            rows = np.empty((0, size + 1), dtype=np.int64)
            common = np.empty(0, dtype=np.int64)
            continue
        rows, common = np.vstack(new_rows), np.concatenate(new_common)
    while len(out) < B - A + 1:
        out.append(np.empty((0, A + len(out)), dtype=np.int64))
    return out


def _chunk_job(args) -> list[np.ndarray]:
    """Worker entry point for the parallel enumeration (picklable, module level)."""
    return _enumerate_positions(*args)


class GroupTable:
    """All valid groups with their cost and heuristic counts, sorted by (anchor, mask).

    Arrays (one entry per group): mask (uint64), size, cost, anchor (student index), and the
    counts T, Q, L, Bl (technical, confident, prefers lead, can lead), bg (per background),
    rc (per speaking rating), low (compressed bits of the low-slot students, see Problem.low).
    `start[a]:end[a]` is the slice of the groups whose anchor is student a.
    """

    def __init__(self, prob: Problem, workers: int = 1):
        ds, p = prob.ds, prob.p
        if ds.n > MAX_N:
            raise ValueError(f"the group table needs N <= {MAX_N} (bitmasks are uint64)")
        self.prob, self.n = prob, ds.n
        order = np.array(ds.order, dtype=np.int64)
        slots_pos = np.array([ds.slots[i] for i in ds.order], dtype=np.int64)
        anchors = list(range(ds.n))
        if workers > 1 and ds.n >= 24:
            from .parallel import map_unordered
            chunks = [anchors[w::workers] for w in range(workers)]
            parts = map_unordered(_chunk_job, [(slots_pos, p.A, p.B, p.alpha, c) for c in chunks],
                                  workers)
            by_size = [np.vstack([pt[k] for pt in parts]) for k in range(p.B - p.A + 1)]
        else:
            by_size = _enumerate_positions(slots_pos, p.A, p.B, p.alpha, anchors)

        masks, sizes, anchor_pos, members = [], [], [], []
        for k, rows in enumerate(by_size):
            size = p.A + k
            idx = order[rows] if len(rows) else np.empty((0, size), dtype=np.int64)
            members.append(idx)
            masks.append(np.bitwise_or.reduce(np.left_shift(np.uint64(1), idx.astype(np.uint64)), axis=1)
                         if len(idx) else np.empty(0, dtype=np.uint64))
            sizes.append(np.full(len(idx), size, dtype=np.int64))
            anchor_pos.append(rows[:, 0] if len(rows) else np.empty(0, dtype=np.int64))
        mask = np.concatenate(masks)
        apos = np.concatenate(anchor_pos)
        feats = self._features(prob, members)
        # order: anchor, then cost (so "g + c(G) < UB" is a prefix), then mask (canonical)
        perm = np.lexsort((mask, feats["cost"], apos))
        for k, v in feats.items():
            setattr(self, k, v[perm])
        self.mask = mask[perm]
        self.size = np.concatenate(sizes)[perm]
        self.count = len(self.mask)
        pad = np.full((self.count, p.B), -1, dtype=np.int64)    # members, padded with -1
        pos = 0
        for idx in members:
            pad[pos:pos + len(idx), :idx.shape[1]] = idx
            pos += len(idx)
        self.members = pad[perm]
        # slice of the groups of every anchor
        apos_sorted = apos[perm]
        self.start = np.zeros(ds.n, dtype=np.int64)
        self.end = np.zeros(ds.n, dtype=np.int64)
        for r, a_ in enumerate(ds.order):
            self.start[a_] = np.searchsorted(apos_sorted, r, side="left")
            self.end[a_] = np.searchsorted(apos_sorted, r, side="right")
        self._tables(prob)

    # ------------------------------------------------------------ group features
    def _features(self, prob: Problem, members: list[np.ndarray]) -> dict[str, np.ndarray]:
        """Cost and heuristic counts of every group, in enumeration order (vectorised; the costs
        are identical to Problem.cost, see the tests)."""
        ds, p = prob.ds, prob.p
        st = ds.students
        tech = np.array([s.technical for s in st], dtype=np.int64)
        conf = np.array([int(s.speaking >= p.rho) for s in st], dtype=np.int64)
        pref = np.array([s.prefers_lead for s in st], dtype=np.int64)
        canl = np.array([s.can_lead for s in st], dtype=np.int64)
        speak = np.array([s.speaking for s in st], dtype=np.int64)
        ro = np.array([s.reserved_outgoing for s in st], dtype=np.int64)
        ca = np.array([s.creative_analytical for s in st], dtype=np.int64)
        bg = np.array([s.background for s in st], dtype=np.int64)
        interests = np.array([s.interests for s in st], dtype=np.int64)
        slots = np.array(ds.slots, dtype=np.int64)
        n_bg, n_int = len(ds.background_names), len(ds.interest_names)
        n_rat = cfg.RATING_MAX - cfg.RATING_MIN + 1
        low_pos = {i: j for j, i in enumerate(prob.low)}
        low_bit = np.array([1 << low_pos[i] if i in low_pos else 0 for i in range(ds.n)], dtype=np.int64)
        w = p.weights

        blocks = {k: [] for k in ("cost", "T", "Q", "L", "Bl", "bg", "rc", "low", "w_ip")}
        for idx in members:
            g, n = idx.shape
            if g == 0:
                for k in blocks:
                    blocks[k].append(np.empty((0, n_bg) if k == "bg" else (0, n_rat) if k == "rc" else 0))
                continue
            T, Q, L, Bl = tech[idx].sum(1), conf[idx].sum(1), pref[idx].sum(1), canl[idx].sum(1)
            bgc = np.stack([(bg[idx] == b).sum(1) for b in range(n_bg)], axis=1)
            rc = np.stack([(speak[idx] == r).sum(1) for r in range(cfg.RATING_MIN, cfg.RATING_MAX + 1)], axis=1)
            D = (bgc > 0).sum(1)
            top = (np.stack([((interests[idx] >> j) & 1).sum(1) for j in range(n_int)], axis=1).max(1)
                   if n_int else np.zeros(g, dtype=np.int64))
            best = speak[idx].max(1)
            shared = np.bitwise_count(np.bitwise_and.reduce(slots[idx], axis=1)).astype(np.int64)

            def var(v):                                        # same operations as Problem.terms
                mu = v.sum(1) / n
                return (v * v).sum(1) / n - mu * mu

            v_max = (cfg.RATING_MAX - cfg.RATING_MIN) ** 2 * (n * n // 4) / (n * n)
            terms = {
                "technical": np.maximum(0, p.m - T) / p.m,
                "speaking": np.maximum(0, p.rho - best) / (p.rho - cfg.RATING_MIN),
                "leadership": np.maximum(0, L - 1) / (n - 1) + (Bl == 0).astype(np.int64),
                "background": (n - D) / (n - 1),
                "interest": 1 - top / n,
                "personality": 1 - (var(ro[idx]) + var(ca[idx])) / (2 * v_max),
                "availability": np.maximum(0, p.tau - shared) / (p.tau - p.alpha),
            }
            wt = {t: w[t] * terms[t] for t in cfg.TERMS}
            cost = np.zeros(g)
            for t in cfg.TERMS:                                # Python's sum(): 0 + t1 + t2 + ...
                cost = cost + wt[t]
            blocks["cost"].append(cost)
            blocks["w_ip"].append(wt["interest"] + wt["personality"])
            blocks["T"].append(T), blocks["Q"].append(Q), blocks["L"].append(L), blocks["Bl"].append(Bl)
            blocks["bg"].append(bgc), blocks["rc"].append(rc)
            blocks["low"].append(np.bitwise_or.reduce(low_bit[idx], axis=1))
        cat = {k: np.concatenate(v) for k, v in blocks.items()}
        count = len(cat["cost"])
        return {"cost": cat["cost"].astype(np.float64),
                "T": cat["T"].astype(np.int64), "Q": cat["Q"].astype(np.int64),
                "L": cat["L"].astype(np.int64), "Bl": cat["Bl"].astype(np.int64),
                "bg": cat["bg"].astype(np.int64).reshape(count, n_bg),
                "rc": cat["rc"].astype(np.int64).reshape(count, n_rat),
                "low": cat["low"].astype(np.int64), "_w_ip": cat["w_ip"].astype(np.float64)}

    def _tables(self, prob: Problem) -> None:
        """Lookup tables of the heuristic terms that are not linear in the counts."""
        ds, p = prob.ds, prob.p
        # leadership bound h_lead(n, L, B_R) for free K
        L_tot, B_tot = popcount(ds.prefers_lead_mask), popcount(ds.can_lead_mask)
        self.lead_tab = None
        if not prob.fixed_k:
            self.lead_tab = np.array([[[prob.leadership_bound(n, L, Bc) for Bc in range(B_tot + 1)]
                                       for L in range(L_tot + 1)] for n in range(ds.n + 1)])
        # availability bound over subsets of the low-slot students
        self.avail_tab = None
        n_low = len(prob.low)
        if n_low <= MAX_LOW_TABLE:
            tab = np.empty(1 << n_low)
            for sub in range(1 << n_low):
                tab[sub] = prob.availability_sum([i for j, i in enumerate(prob.low) if sub >> j & 1])
            self.avail_tab = tab
        # remainder sizes that can still be partitioned (free K)
        self.rest_ok = np.array([prob.remainder_ok(r) for r in range(ds.n + 1)])
        self.k_low = np.array([prob.ks(r).start if len(prob.ks(r)) else 0 for r in range(ds.n + 1)])
        self.k_high = np.array([prob.ks(r).stop - 1 if len(prob.ks(r)) else 0 for r in range(ds.n + 1)])
        self.compat = [np.uint64(c) for c in ds.compat]
        self.weights = p.weights
        self._share = None
        self._py: dict[int, tuple[list[int], list[float], list[int]]] = {}
        self._py_shares: dict[int, tuple[list[float], list[float]]] = {}

    def py_lists(self, a: int) -> tuple[list[int], list[float], list[int]]:
        """(masks, costs, sizes) of anchor a's groups as Python lists, sorted by cost."""
        v = self._py.get(a)
        if v is None:
            lo, hi = int(self.start[a]), int(self.end[a])
            v = self._py[a] = (self.mask[lo:hi].tolist(), self.cost[lo:hi].tolist(),
                               self.size[lo:hi].tolist())
        return v

    def py_shares(self, a: int) -> tuple[list[float], list[float]]:
        """(Σ_{i∈G} share_i, Σ_{i∈G} share_IP,i) of anchor a's groups as Python lists, in the order
        of py_lists."""
        v = self._py_shares.get(a)
        if v is None:
            if self._share is None:
                self._init_shares()
            lo, hi = int(self.start[a]), int(self.end[a])
            v = self._py_shares[a] = (self.S_of_group[lo:hi].tolist(), self.S_IP_of_group[lo:hi].tolist())
        return v

    def cost_prefix(self, a: int, g: float, ub: float) -> int:
        """Number of anchor a's groups (cost-sorted) that may satisfy g + c(G) < ub: a superset
        (binary search with a safety margin); the exact test is applied by the caller."""
        costs = self.py_lists(a)[1]
        if ub == INF:
            return len(costs)
        return bisect.bisect_right(costs, (ub - g) + 1e-9 * max(1.0, abs(ub)))

    # ---------------------------------------------------------------- successors
    def children(self, R: int, a: int, groups_left: int = 0, allowed: int | None = None,
                 g: float | None = None, ub: float | None = None) -> np.ndarray:
        """Indices of the successors of state R with anchor a: G ⊆ R, partitionable remainder
        (with fixed K: exactly groups_left − 1 groups after G). `allowed` (optional "pool")
        further restricts the members to a subset.

        With g and ub (DFS-BB), only groups with g + c(G) < ub are returned. The groups of an
        anchor are sorted by cost, so they form a prefix: a binary search with a safety margin
        finds a superset, and the exact test is applied to it."""
        lo, hi = int(self.start[a]), int(self.end[a])
        if g is not None and ub is not None and ub != INF:
            cut = (ub - g) + 1e-9 * max(1.0, abs(ub))
            hi = lo + int(np.searchsorted(self.cost[lo:hi], cut, side="right"))
        if lo >= hi:
            return np.empty(0, dtype=np.int64)
        forbid = np.uint64((self.prob.ds.full_mask & ~(R if allowed is None else R & allowed)))
        m = self.mask[lo:hi]
        rest = popcount(R) - self.size[lo:hi]
        if self.prob.fixed_k:
            k = groups_left - 1
            ok = (k >= 0) & (rest >= k * self.prob.p.A) & (rest <= k * self.prob.p.B)
        else:
            ok = self.rest_ok[rest]
        keep = ((m & forbid) == 0) & ok
        if g is not None and ub is not None:
            keep &= (g + self.cost[lo:hi]) < ub
        return np.flatnonzero(keep) + lo

    def child_bounds(self, R: int, groups_left: int, sel: np.ndarray, bound: str = "H",
                     sums: tuple[float, float] | None = None) -> np.ndarray:
        """The bound of R \\ G for every selected group G (INF where it is ∞): H, or with
        bound="counting" the five counting terms only. Identical to Problem.h.
        sums: (S(R), S_IP(R)) of the parent if known (DFS-BB passes them down), else computed."""
        full = bound == "H"
        prob, ds, p, w = self.prob, self.prob.ds, self.prob.p, self.weights
        if len(sel) == 0:
            return np.empty(0)
        n = popcount(R)
        n2 = n - self.size[sel]
        T2 = popcount(R & ds.technical_mask) - self.T[sel]
        Q2 = popcount(R & ds.confident_mask) - self.Q[sel]
        L2 = popcount(R & ds.prefers_lead_mask) - self.L[sel]
        B2 = popcount(R & ds.can_lead_mask) - self.Bl[sel]
        if prob.fixed_k:
            k = groups_left - 1
            k_low = np.full(len(sel), k, dtype=np.int64)
            k_high = k_low
            lead = p.w_leadership * (np.maximum(0, L2 - k) / (p.B - 1) + np.maximum(0, k - B2))
        else:
            k_low, k_high = self.k_low[n2], self.k_high[n2]
            lead = self.lead_tab[n2, L2, B2]
        technical = w["technical"] * np.maximum(0, p.m * k_low - T2) / p.m
        if full:
            speaking = self._speaking_tight(R, sel, k_low, Q2)
        else:
            speaking = w["speaking"] * np.maximum(0, k_low - Q2) / (p.rho - cfg.RATING_MIN)
        bg_R = np.array([popcount(R & b) for b in ds.background_masks], dtype=np.int64)
        covered = np.minimum(bg_R[None, :] - self.bg[sel], k_high[:, None]).sum(1)
        background = w["background"] * np.maximum(0, n2 - covered) / (p.B - 1)
        R_low = 0
        for j, i in enumerate(prob.low):
            if R >> i & 1:
                R_low |= 1 << j
        child_low = R_low & ~self.low[sel]
        if self.avail_tab is not None:
            avail = self.avail_tab[child_low]
        else:
            avail = np.array([prob.availability_sum([i for j, i in enumerate(prob.low) if c >> j & 1])
                              for c in child_low.tolist()])
        availability = w["availability"] * avail
        h = technical + speaking + lead + background + availability
        if full:                                               # H = max(H_count, S), incremental sums
            S, S_IP = self.shares_after(sel, sums if sums is not None else self.share_sums(R))
            H_count = h + S_IP
            h = np.where(H_count >= S, H_count, S)
        return np.where(self.dead(R, sel), INF, h)

    def dead(self, R: int, sel: np.ndarray) -> np.ndarray:
        """Structural check of every child (see Problem.structurally_dead)."""
        ds, p = self.prob.ds, self.prob.p
        need, Bmax = p.A - 1, p.B
        dead = np.zeros(len(sel), dtype=bool)
        m = None
        Rm = R
        while Rm:
            low = Rm & -Rm
            i = low.bit_length() - 1
            Rm ^= low
            deg = popcount(ds.compat[i] & R)
            if deg - Bmax >= need:
                continue
            if m is None:
                m = self.mask[sel]
            cnt = np.bitwise_count(m & self.compat[i]).astype(np.int64)
            in_g = ((m >> np.uint64(i)) & np.uint64(1)).astype(bool)
            dead |= (~in_g) & (deg - cnt < need)
        return dead

    # ------------------------------------------------------------- terms of H only
    def _speaking_tight(self, R, sel, k_low, Q2) -> np.ndarray:
        """Vectorised Problem._speaking_tight."""
        ds, p = self.prob.ds, self.prob.p
        rc_R = np.array([popcount(R & ds.rating_masks[r]) for r in range(cfg.RATING_MIN, cfg.RATING_MAX + 1)])
        present = (rc_R[None, :] - self.rc[sel]) > 0
        r_low = np.full(len(sel), cfg.RATING_MIN, dtype=np.int64)
        for r in range(cfg.RATING_MIN, p.rho):                 # the highest present rating below ρ wins
            r_low = np.where(present[:, r - cfg.RATING_MIN], r, r_low)
        val = p.w_speaking * (k_low - Q2) * (p.rho - r_low) / (p.rho - cfg.RATING_MIN)
        return np.where(k_low > Q2, val, 0.0)

    def shares_after(self, sel: np.ndarray, sums: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        """(S(R \\ G), S_IP(R \\ G)) for every selected group G, from sums = (S(R), S_IP(R)):
        S(R \\ G) = S(R) − Σ_{i∈G} share_i, and the same for S_IP (exact, see SHARE_BITS)."""
        if self._share is None:
            self._init_shares()
        return sums[0] - self.S_of_group[sel], sums[1] - self.S_IP_of_group[sel]

    def share_sums(self, R: int) -> tuple[float, float]:
        """(S(R), S_IP(R)) (exact: shares lie on a dyadic grid)."""
        if self._share is None:
            self._init_shares()
        share, share_IP = self.prob.shares()
        idx = [i for i in range(self.n) if R >> i & 1]
        return sum(share[i] for i in idx), sum(share_IP[i] for i in idx)

    def _init_shares(self) -> None:
        """Per-group sums of the members' shares, Σ_{i∈G} share_i and Σ_{i∈G} share_IP,i
        (exact, see SHARE_BITS)."""
        share, share_IP = self.prob.shares()
        a = np.append(np.array(share), 0.0)                    # index -1 (padding) -> 0
        b = np.append(np.array(share_IP), 0.0)
        self.S_of_group = a[self.members].sum(1)
        self.S_IP_of_group = b[self.members].sum(1)
        self._share = True

    def shares_from_groups(self) -> tuple[list[float], list[float]]:
        """share_i = cheapest share c(G)/|G| (and share_IP,i, interest + personality only) per
        student, rounded down to the 2**-SHARE_BITS grid."""
        m_all = np.full(self.n, INF)
        m_ip = np.full(self.n, INF)
        per_all = self.cost / self.size
        per_ip = self._w_ip / self.size
        for col in range(self.members.shape[1]):
            ok = self.members[:, col] >= 0
            np.minimum.at(m_all, self.members[ok, col], per_all[ok])
            np.minimum.at(m_ip, self.members[ok, col], per_ip[ok])
        scale = float(1 << SHARE_BITS)
        down = lambda v: v if v == INF else float(np.floor(v * scale) / scale)  # noqa: E731
        return [down(v) for v in m_all.tolist()], [down(v) for v in m_ip.tolist()]
