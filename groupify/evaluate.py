"""Validation, reporting, random baseline, heuristic inspector and export."""
from __future__ import annotations

import csv
import io
import random
import statistics

from . import config as cfg
from .bits import members, popcount
from .config import TERMS
from .problem import INF, Problem
from .search import anchor_of


# ----------------------------------------------------------------- hard checks
def check_hard(prob: Problem, groups: list[int]) -> list[str]:
    """Empty list = every hard constraint holds."""
    p, ds = prob.p, prob.ds
    errors, seen = [], 0
    for k, G in enumerate(groups, 1):
        if seen & G:
            errors.append(f"group {k}: contains students already placed")
        seen |= G
        size = popcount(G)
        if not p.A <= size <= p.B:
            errors.append(f"group {k}: size {size} outside [{p.A}, {p.B}]")
        if popcount(prob.common(G)) < p.alpha:
            errors.append(f"group {k}: fewer than {p.alpha} common free slot(s)")
    if seen != ds.full_mask:
        errors.append(f"{ds.n - popcount(seen)} student(s) unassigned")
    if p.K is not None and len(groups) != p.K:
        errors.append(f"{len(groups)} groups instead of the required {p.K}")
    return errors


def validation(prob: Problem, groups: list[int]) -> dict:
    """Counts for the hard constraints: students placed exactly once, groups of valid size,
    groups sharing at least α free slots, and the number of violations reported by check_hard."""
    p, ds = prob.p, prob.ds
    times = [0] * ds.n
    for G in groups:
        for i in members(G):
            times[i] += 1
    return {"students": ds.n, "groups": len(groups),
            "assigned_once": sum(1 for t in times if t == 1),
            "size_ok": sum(1 for G in groups if p.A <= popcount(G) <= p.B),
            "slots_ok": sum(1 for G in groups if popcount(prob.common(G)) >= p.alpha),
            "violations": len(check_hard(prob, groups))}


# --------------------------------------------------------------------- report
def group_rows(prob: Problem, groups: list[int]) -> list[dict]:
    """One summary dict per group: members, counts, common slots, cost and weighted terms."""
    ds = prob.ds
    rows = []
    for k, G in enumerate(groups, 1):
        com = prob.common(G)
        wt = prob.weighted_terms(G)
        rows.append({
            "group": k, "size": popcount(G), "members": members(G),
            "technical": popcount(G & ds.technical_mask),
            "confident_speakers": popcount(G & ds.confident_mask),
            "prefer_lead": popcount(G & ds.prefers_lead_mask),
            "backgrounds": sum(1 for b in ds.background_masks if G & b),
            "common_slots": popcount(com), "common_slot_labels": [cfg.slot_label(b) for b in members(com)],
            "cost": sum(wt.values()), "terms": wt, "penalties": prob.terms(G),
        })
    return rows


def report(prob: Problem, groups: list[int], title: str = "") -> str:
    """Plain-text table of the groups (size, counts per criterion, common slots, cost)."""
    ds = prob.ds
    rows = group_rows(prob, groups)
    errs = check_hard(prob, groups)
    out = [f"== {title} ==" if title else "",
           f"{'grp':>3} {'size':>4} {'tech':>4} {'conf':>4} {'lead':>4} {'bgs':>3} {'slots':>5} {'cost':>6}  members"]
    for r in rows:
        out.append(f"{r['group']:>3} {r['size']:>4} {r['technical']:>4} {r['confident_speakers']:>4} "
                   f"{r['prefer_lead']:>4} {r['backgrounds']:>3} {r['common_slots']:>5} "
                   f"{r['cost']:>6.2f}  " + " ".join(ds.label(i) for i in r["members"]))
    by_term = {t: sum(r["terms"][t] for r in rows) for t in TERMS}
    out.append(f"total cost = {prob.total_cost(groups):.3f}   by term: " +
               ", ".join(f"{t}={v:.2f}" for t, v in by_term.items()))
    out.append("hard constraints: " + ("OK" if not errs else "VIOLATED -> " + "; ".join(errs)))
    return "\n".join(out)


# ------------------------------------------------------------ random baseline
def random_partition(prob: Problem, rng: random.Random) -> list[int]:
    """What instructors do today: shuffle and cut into groups of valid size (ignores availability)."""
    n = prob.ds.n
    k = prob.p.K or prob.ks(n).start
    base, extra = divmod(n, k)
    sizes = [base + (1 if i < extra else 0) for i in range(k)]
    order = list(range(n))
    rng.shuffle(order)
    groups, pos = [], 0
    for s in sizes:
        G = 0
        for i in order[pos:pos + s]:
            G |= 1 << i
        groups.append(G)
        pos += s
    return groups


#: random partitions drawn for the baseline (command line and web app)
BASELINE_DRAWS = 2000


def random_baseline(prob: Problem, trials: int = BASELINE_DRAWS, seed: int = 0) -> dict:
    """Cost of random partitions into valid sizes: mean, sd, best, and the share of random groups
    with no common free slot. Random partitions ignore the hard availability constraint (in the model
    they would be infeasible); they are scored with the soft penalties only, so a group with no common
    slot pays the availability penalty (τ − 0)/(τ − α) = 4/3 with the defaults."""
    rng = random.Random(seed)
    costs, cant_meet, groups_total = [], 0, 0
    for _ in range(trials):
        part = random_partition(prob, rng)
        costs.append(prob.total_cost(part))
        cant_meet += sum(1 for G in part if popcount(prob.common(G)) < prob.p.alpha)
        groups_total += len(part)
    return {"trials": trials, "mean_cost": statistics.mean(costs),
            "stdev_cost": statistics.pstdev(costs), "best_cost": min(costs),
            "share_groups_that_cannot_meet": cant_meet / groups_total}


# ------------------------------------------------------- heuristic inspector
def heuristic_path(prob: Problem, groups: list[int]) -> list[dict]:
    """Walk the solution in anchor order and, at every state, compare the heuristic with the
    cost that this particular solution still has to pay. Since h <= optimal cost-to-go
    <= that remaining cost, the bars should never cross: a visual check of admissibility."""
    ds = prob.ds
    todo = list(groups)
    s = prob.start_state()
    steps = []
    remaining = prob.total_cost(groups)
    while True:
        parts = prob.h_parts(s)
        steps.append({
            "groups_closed": len(groups) - len(todo), "students_left": popcount(prob.R_of(s)),
            "remaining_cost_of_this_solution": remaining,
            "h": None if parts is None else parts["h"],
            "parts": None if parts is None else {k: (list(v) if isinstance(v, tuple) else v)
                                                 for k, v in parts.items()},
        })
        if not todo:
            break
        a = anchor_of(prob, prob.R_of(s))
        G = next(G for G in todo if G >> a & 1)
        todo.remove(G)
        remaining -= prob.cost(G)
        s = prob.pack(prob.R_of(s) ^ G, prob.groups_left(s) - 1)
    return steps


# --------------------------------------------------------------------- export
def assignment_csv(prob: Problem, groups: list[int]) -> str:
    """The assignment as CSV text: one row per student, with its group and the group's common slots."""
    ds = prob.ds
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(["group", "student", "survey_row", "background", "background_group", "master",
                "skills", "public_speaking", "teamwork", "common_slots_of_group"])
    for k, G in enumerate(groups, 1):
        slots = ", ".join(cfg.slot_label(b) for b in members(prob.common(G)))
        for i in members(G):
            s, m = ds.students[i], ds.students[i].meta
            w.writerow([k, s.sid, m.get("row", ""), m.get("background", ""),
                        ds.background_names[s.background], m.get("master", ""),
                        m.get("skills", ""), s.speaking, m.get("teamwork", ""), slots])
    return f.getvalue()


def export_csv(prob: Problem, groups: list[int], path: str) -> None:
    """Write the assignment (see assignment_csv) to a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(assignment_csv(prob, groups))


def plot_dashboard(prob: Problem, groups: list[int], baseline: dict, path: str) -> None:
    """Four panels: cost per group by term, skill coverage, common slots, baseline vs search."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = group_rows(prob, groups)
    ks = [r["group"] for r in rows]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    bottom = [0.0] * len(rows)
    for t in TERMS:
        vals = [r["terms"][t] for r in rows]
        ax[0][0].bar(ks, vals, bottom=bottom, label=t)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax[0][0].set(title="Cost per group by term", xlabel="group", ylabel="weighted cost")
    ax[0][0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))

    x = range(len(rows))
    ax[0][1].bar([i - 0.2 for i in x], [r["technical"] for r in rows], 0.4, label="technical (Python/data)")
    ax[0][1].bar([i + 0.2 for i in x], [r["confident_speakers"] for r in rows], 0.4, label="confident speakers")
    ax[0][1].axhline(1, ls="--", c="grey", lw=1)
    ax[0][1].set(title="Skill coverage (dashed = minimum 1)", xticks=list(x), xticklabels=ks, xlabel="group")
    ax[0][1].legend(fontsize=7)

    ax[1][0].bar(ks, [r["common_slots"] for r in rows], color="tab:green")
    ax[1][0].axhline(prob.p.alpha, ls="--", c="red", lw=1)
    ax[1][0].axhline(prob.p.tau, ls=":", c="grey", lw=1)
    ax[1][0].set(title="Common free slots (red = hard minimum, grey = target)", xlabel="group")

    ax[1][1].bar(["Random\n(mean)", "Groupify"], [baseline["mean_cost"], prob.total_cost(groups)],
                 yerr=[baseline["stdev_cost"], 0], color=["lightgrey", "tab:blue"])
    ax[1][1].set(title=f"Total cost (random: {baseline['share_groups_that_cannot_meet']:.0%} of groups cannot meet)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
