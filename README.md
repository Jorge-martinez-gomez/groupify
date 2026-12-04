# Groupify

**Group formation made easy, group formation made optimal.**

Groupify splits a cohort of students into project groups from a short survey. Every group has a valid size and at
least one common free time slot (the **hard constraints**, always met). Among all such partitions, Groupify searches
for the one with the lowest total cost C(𝒫) = Σ c(G), where c(G) is a weighted sum of seven penalties (**soft
criteria**), each between 0 and 1:

| Criterion | Weight | Penalised when the group … |
|---|---|---|
| Shared availability | 3 | shares fewer than 4 free slots |
| Technical skills | 2 | has no student with Python or data-analysis skills |
| Public speaking | 2 | has nobody with speaking confidence ≥ 4 (of 5) |
| Leadership | 2 | has nobody able to lead, or several who prefer to lead |
| Background diversity | 1 | repeats academic backgrounds |
| Personality diversity | 1 | has little variance in reserved–outgoing and creative–analytical |
| Shared interests | 0.5 | has no project topic common to all members |

Semester project for *Introduction to Artificial Intelligence*, MSc AI in Medicine, University of Bern, 2026.

## Quick start

Python 3.10 or newer.

```bash
pip install -r requirements.txt          # pandas, numpy, matplotlib
python -m groupify.server                # web app on http://127.0.0.1:8000
python -m groupify --synthetic 20        # command line on 20 made-up students
python -m unittest discover -s tests     # tests
```

The web app runs a made-up example or a survey uploaded as a Google Forms CSV, and replays every search step by step
(each view has a **How to read this** guide). The command line takes `--csv PATH` and writes the groups to
`out/assignment.csv`; `python -m groupify --help` lists every parameter.

## The search problem

| | |
|---|---|
| **State** | the set R of students who do not have a group yet |
| **Action** | form one complete valid group G ⊆ R that contains the *anchor*: the most constrained student left (fewest free slots; the "minimum remaining values" rule). Every partition is then reached along exactly one path |
| **Cost** | c(G) |
| **Start / goal** | R = all students / R = ∅ |

Searching by complete groups keeps the tree shallow (one level per group) but very wide: for 44 students the first
expansion alone has up to 135,751 candidate groups.

**Heuristic.** H(R) is an admissible lower bound on the cost still needed to group R: the sum of five counting
bounds (technical skills, speaking, leadership, background, availability), with H = ∞ when R can no longer be split
into valid groups. A stronger bound, H_strong, adds that every remaining student pays at least its *cheapest share*
c(G)/|G| over the valid groups it can join. H_strong is also admissible and dominates H (H_strong ≥ H in every
state).

## The pipeline

```mermaid
flowchart LR
    S[("Survey CSV")] --> A["<b>1. Restricted A*</b><br/>8 starts, ω from 2 to 6<br/>Top-M = 30"]
    A --> H["<b>2. Hill climbing</b><br/>best-improvement swaps<br/>best result = UB"]
    H --> B["<b>3. DFS branch & bound</b><br/>prune g + H ≥ UB"]
    B --> R[("Groups")]
```

1. **Restricted A\*** builds good feasible partitions quickly. It expands states in order of f_ω = g + ω·H_strong
   with ω > 1 (ω = 1 is plain A\*; a larger ω behaves more like greedy best-first search) and keeps only the 30 best
   successors of each expansion, a beam. It runs 8 times, with ω = 3, 2.5, 2, 2.75, 3.5, 4, 5, 6 (random
   tie-breaking from the second run on), in parallel within a 120 s budget.
2. **Hill climbing** improves each of these starts: at every step it applies the pairwise student swap that lowers
   the cost most, until no swap helps (a local optimum). The best result becomes the upper bound UB.
3. **DFS branch & bound** searches the whole tree depth-first with H, tries children in order of c(G) + H(R \ G),
   and prunes every node with g + H ≥ UB. If it finishes, the best partition is **proven optimal**; at its time
   limit (60 s) it returns the best partition found, never worse than hill climbing. It skips states already
   searched with a lower or equal g, and splits the tree across worker processes that share UB.

## Results

**Our cohort:** 44 students, groups of 4–5, at least 1 common free slot; 181,219 valid groups. Default settings,
one laptop (AMD Ryzen 7 7730U, 8 cores / 16 threads, Windows 11, Python 3.14), about 100 s in total.

| Step | Cost | Groups | Notes |
|---|---|---|---|
| Restricted A\* | 22.353 | 10 | best of 8 starts (ω = 2: 72,663 expansions, about 30 s) |
| Hill climbing | **22.221** | 10 | 3 swaps from the ω = 2 start |
| DFS branch & bound | 22.221 | 10 | ~17 million expanded nodes in 60 s, no improvement, not proven optimal |
| Random assignment | 46.69 ± 1.64 | | 2,000 draws; 85 % of random groups share no free slot |

Every group shares at least one free slot, and the cost is half that of a random assignment. It splits into
availability 10.00, personality 8.02, background 3.00 and interests 1.20; technical skills, speaking and leadership
are always satisfied in this cohort (41 of 44 students are technical, 27 can lead).

**Distance to the optimum.** As a check outside Groupify, we computed the exact optimum with an integer linear
programming solver: C\* = 20.048, also with 10 groups. Groupify's result is 10.8 % above it. DFS-BB proves the
optimum on random subsets of up to 24 students, always matching the solver, but not for all 44 within minutes:
at the root H = 3.5 against a cost of about 20, so almost nothing can be pruned in the first levels.

**Why the bounds matter.** With H instead of H_strong, restricted A\* found no partition within 60 s for any ω
from 1.5 to 1000: H ≈ 0 once the few students with little availability are placed, so f_ω ≈ g and the search
behaves like uniform-cost search. With H_strong (10.9 at the root) and ω = 3, it finds one in 0.2 s.

**Speed.** DFS-BB was made faster without changing any result (each change is tested against a reference
implementation): valid groups are precomputed once, the child loop stops at the first pruned child, H is
vectorised and cached, and the tree is split across processes.

| DFS-BB | Before | After, 1 process | After, 16 processes |
|---|---|---|---|
| Time to prove the optimum, 9 survey subsets of 16–24 students | 142.1 s | 53.1 s | 36.3 s |
| Full survey, expanded nodes per second | 1,167 | 53,350 | 300,591 |

Starting the worker processes takes about 1.3 s, so they pay off from about 24 students. `python -m groupify.benchmark`
repeats these measurements.

## Tests

86 tests: every penalty and heuristic term against its formula; admissibility of H and H_strong, exact A\* and DFS-BB
against brute force on small made-up cohorts; every speed-up and the parallel search against reference
implementations; the web server; input validation. Tests on the real survey run only if `data/Survey_1.csv` exists.

## Project structure

```
groupify/          Python package
  __main__.py      command line            server.py   web server; web/ = frontend (vanilla JS, bundled fonts)
  config.py        parameters, survey      data.py     CSV → students, slot bitmasks, anchor order
  problem.py       cost c(G), H, H_strong  groups.py   precomputed valid groups (numpy)
  search.py        A* (exact, restricted)  improve.py  hill climbing
  dfbb.py          DFS branch & bound      parallel.py worker processes
  pipeline.py      the three steps         evaluate.py checks, random baseline, export
  tracing.py       search recordings       benchmark.py, synthetic.py, bits.py
tests/             unit tests
data/              survey data (not included: real answers of students)
```

## Team

Nicolás Torres González · Mario Lobo Alonso · Maria Vives Ferrer · Ali Samaris · Edrinë Krasniqi · Jorge Martínez Gómez
