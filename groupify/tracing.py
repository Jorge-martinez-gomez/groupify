"""Recorders that capture what each algorithm does, so the web frontend can replay it.

They are plain objects with `to_dict()` (JSON-friendly). Passing `tracer=None` to the
algorithms costs nothing. Students are always referred to by their index in the Dataset.
A drawing is limited in size; every recorder says what it covers, and nothing beyond that
limit is invented: what is not recorded is reported as such.
"""
from __future__ import annotations

import time

from .bits import members, popcount

GroupBits = int          # a group or a set of students as a bitmask
#: at most this many points of the frontier-size series are sent to the page (evenly spaced)
SERIES_POINTS = 2000


# ------------------------------------------------------------------------ A*
class AStarTrace:
    """Search tree of A*.

    * The first expansions, in order, until the drawing holds `max_nodes` nodes (each expansion
      draws its best `max_children` children). After that no expansion is drawn ("truncated").
    * For every drawn node, what happened to it later in the run: expanded after the drawing
      stopped ("xl"), or dropped because a cheaper path to the same state was found ("drop").
    * The path from the root to the goal, always complete: nodes beyond the drawing are added
      and marked "late".
    * The frontier size after every expansion of the whole run.
    """

    def __init__(self, prob, max_nodes: int = 12000, max_children: int = 10):
        self.prob, self.max_nodes, self.max_children = prob, max_nodes, max_children
        self.nodes: dict[int, dict] = {}
        self.expansions: list[dict] = []     # the drawn expansions: a prefix of the run, in order
        self.truncated = False               # True once an expansion could not be drawn
        self.final_path: list[int] = []      # node ids from the root to the goal
        self.frontier: list[int] = []        # frontier size after every expansion (whole run)
        self.expanded_at: dict[int, int] = {}   # node id -> expansion index (whole run)
        self.total = 0                       # expansions of the whole run
        self.goal_after: int | None = None   # expansions done when the goal was taken

    def _node(self, nid: int, parent: int, group: GroupBits, cost: float, g: float, h: float, f: float,
              remaining: int, step: int, force: bool = False) -> dict | None:
        if nid in self.nodes:
            return self.nodes[nid]
        if len(self.nodes) >= self.max_nodes and not force:
            self.truncated = True
            return None
        depth = self.nodes[parent]["d"] + 1 if parent in self.nodes else 0
        node = {"id": nid, "p": parent, "d": depth, "G": members(group) if group else [],
                "c": round(cost, 4), "g": round(g, 4), "h": round(h, 4), "f": round(f, 4),
                "n": remaining, "s": step, "x": None}
        self.nodes[nid] = node
        return node

    def root(self, nid: int, state: int, h: float, f: float) -> None:
        """The start node (all students unassigned): g = 0, f = ω·H."""
        self._node(nid, -1, 0, 0.0, 0.0, h, f, popcount(self.prob.R_of(state)), 0)

    def expand(self, nid: int, parent: int, group: GroupBits, cost: float, g: float, h: float, f: float,
               state: int, step: int, gen_step: int, frontier: int, n_successors: int,
               children: list[tuple]) -> None:
        """Expansion number `step` (0-based). children: (nid, group, cost, g, h, f, state) of the
        children pushed; only the best few are drawn."""
        self.frontier.append(frontier)
        self.expanded_at[nid] = step
        self.total = step + 1
        if self.truncated:                   # the drawing has stopped: only note drawn nodes
            node = self.nodes.get(nid)
            if node is not None:
                node["xl"] = step
            return
        node = self._node(nid, parent, group, cost, g, h, f, popcount(self.prob.R_of(state)), gen_step)
        if node is None:
            return
        node["x"] = step
        kids = []
        for kid in sorted(children, key=lambda k: k[5])[:self.max_children]:
            kn = self._node(kid[0], nid, kid[1], kid[2], kid[3], kid[4], kid[5],
                            popcount(self.prob.R_of(kid[6])), step + 1)
            if kn:
                kids.append(kid[0])
        self.expansions.append({"id": nid, "frontier": frontier, "successors": n_successors,
                                "pushed": len(children), "kids": kids})

    def drop(self, nid: int) -> None:
        """A node taken from the frontier and dropped: a cheaper path to its state was found."""
        node = self.nodes.get(nid)
        if node is not None:
            node["drop"] = self.total

    def goal(self, nid: int, chain: list[tuple]) -> None:
        """chain: [(nid, parent, group, cost, g, h, f, state)] from root to goal. Every node of
        it is drawn, also beyond the drawing limit ("late": not reached by the drawn steps)."""
        self.goal_after = self.total
        self.final_path = [c[0] for c in chain]
        for c in chain:
            known = c[0] in self.nodes
            node = self._node(c[0], c[1], c[2], c[3], c[4], c[5], c[6],
                              popcount(self.prob.R_of(c[7])), len(self.expansions), force=True)
            if not known:
                node["late"] = True
                if c[0] in self.expanded_at:
                    node["xl"] = self.expanded_at[c[0]]

    def to_dict(self) -> dict:
        """JSON-friendly trace for the frontend."""
        n = len(self.frontier)
        every = max(1, -(-n // SERIES_POINTS))
        idx = list(range(0, n, every)) + ([n - 1] if n and (n - 1) % every else [])
        return {"kind": "astar", "nodes": list(self.nodes.values()), "expansions": self.expansions,
                "final_path": self.final_path, "truncated": self.truncated,
                "max_children": self.max_children, "max_nodes": self.max_nodes,
                "total_expansions": self.total, "goal_after": self.goal_after,
                "frontier_series": [[i + 1, self.frontier[i]] for i in idx]}


# -------------------------------------------------------------- hill climbing
class HillClimbTrace:
    """Every accepted swap/move and every random kick, with the full partition after it."""

    def __init__(self, prob) -> None:
        self.prob = prob
        self.events: list[dict] = []
        self.info: dict = {}                 # how the last descent ended (set by improve.descend)

    @staticmethod
    def _snap(groups: list[GroupBits]) -> list[list[int]]:
        return [members(G) for G in groups]

    def start(self, groups: list[GroupBits], total: float, run: int = 0) -> None:
        """A run starts from a starting partition (one of the R_HC runs)."""
        self.events.append({"type": "start", "restart": run, "total": round(total, 4),
                            "groups": self._snap(groups)})

    def reset(self, groups: list[GroupBits], total: float, run: int, kick: int = 0) -> None:
        """Optional (kicks): a kick restart starts again from the best partition."""
        self.events.append({"type": "reset", "restart": run, "kick": kick, "total": round(total, 4),
                            "groups": self._snap(groups)})

    def move(self, kind: str, restart: int, groups_before: list[GroupBits], i: int, j: int, new_i: GroupBits,
             new_j: GroupBits, delta: float, total: float, groups_after: list[GroupBits],
             info: dict | None = None) -> None:
        """An applied swap (or move/kick, optional) with the partition after it. `info`: how many
        feasible and improving neighbours were evaluated for this step."""
        gi, gj = groups_before[i], groups_before[j]
        left_i = members(gi & ~new_i)      # leave group i, go to j
        left_j = members(gj & ~new_j)      # leave group j, go to i
        moved = ([{"student": a, "from": i, "to": j} for a in left_i] +
                 [{"student": b, "from": j, "to": i} for b in left_j])
        self.events.append({
            "type": kind, "restart": restart,
            "kind": "swap" if left_i and left_j else "move",
            "groups_involved": [i, j], "moved": moved,
            "delta": round(delta, 4), "total": round(total, 4), **(info or {}),
            "groups": self._snap(groups_after)})

    def restart_end(self, restart: int, total: float, accepted: bool, best: float, kick: int = 0) -> None:
        """End of a descent (local optimum or I_max reached)."""
        self.events.append({"type": "restart_end", "restart": restart, "kick": kick,
                            "total": round(total, 4), "accepted": accepted, "best": round(best, 4),
                            **self.info})
        self.info = {}

    def to_dict(self) -> dict:
        """JSON-friendly trace for the frontend."""
        return {"kind": "hill", "events": self.events}


# ------------------------------------------------------------ DFS branch & bound
class BnBTrace:
    """DFS-BB visits in depth-first order (the first `max_nodes` are drawn) and every
    improvement of UB. A visit is a node whose bound was tested: the root and every child
    tried, whether it is then expanded, pruned, skipped as already seen, or a complete partition.

    stop_when_full: the search is stopped once the drawing is full (a drawing pass beside a
    parallel run, see dfbb.draw_dfbb)."""

    def __init__(self, prob, max_nodes: int = 6000, stop_when_full: bool = False) -> None:
        self.prob, self.max_nodes, self.stop_when_full = prob, max_nodes, stop_when_full
        self.nodes: list[dict] = []
        self.incumbents: list[dict] = []      # every improvement of the upper bound
        self.visited = 0
        self.t0 = time.perf_counter()

    @property
    def full(self) -> bool:
        """True once `max_nodes` visits are drawn."""
        return len(self.nodes) >= self.max_nodes

    def enter(self, parent: int, depth: int, group: GroupBits, cost: float, g: float, h: float, upper: float,
              state: int) -> int:
        """A node is visited; returns its node id (-1 once the drawing is full)."""
        self.visited += 1
        if self.full:
            return -1
        nid = len(self.nodes)
        self.nodes.append({"id": nid, "p": parent, "d": depth, "G": members(group) if group else [],
                           "c": round(cost, 4), "g": round(g, 4),
                           "h": None if h == float("inf") else round(h, 4),
                           "U": None if upper == float("inf") else round(upper, 4),
                           "n": popcount(state & self.prob.ds.full_mask), "st": "open"})
        return nid

    def status(self, nid: int, status: str, cut: int = 0, kids: int | None = None) -> None:
        """Outcome of a visited node: expanded, pruned_bound, pruned_seen, goal or goal_improved.
        `cut` = later siblings skipped by the early break; `kids` = children of an expanded node
        that can still beat UB (g + c(G) < UB), tried in order of c(G) + H."""
        if nid >= 0:
            node = self.nodes[nid]
            node["st"] = status
            if cut:
                node["cut"] = cut
            if kids is not None:
                node["k"] = kids

    def incumbent(self, cost: float, groups: list[GroupBits]) -> None:
        """A new incumbent (UB lowered)."""
        self.incumbents.append({"visited": self.visited, "cost": round(cost, 4),
                                "seconds": round(time.perf_counter() - self.t0, 3),
                                "groups": [members(G) for G in groups]})

    def to_dict(self) -> dict:
        """JSON-friendly trace for the frontend."""
        return {"kind": "bnb", "nodes": self.nodes, "visited": self.visited, "max_nodes": self.max_nodes,
                "truncated": self.visited > len(self.nodes), "incumbents": self.incumbents}
