# Groupify

Groupify splits a class into project groups from the answers to a short survey. Every group has 4–5 students who
share at least one free time slot. Among all partitions that meet these two rules, Groupify searches for the one with
the lowest total cost C(𝒫) = Σ c(G), where c(G) adds up seven weighted penalties, each between 0 and 1:

| A group is penalised when it … | Weight |
|---|---|
| shares fewer than 4 free slots | 3 |
| has no student with Python or data-analysis skills | 2 |
| has nobody with speaking confidence of at least 4 out of 5 | 2 |
| has nobody able to lead, or several students who prefer to lead | 2 |
| repeats academic backgrounds | 1 |
| has little variety in personality (reserved–outgoing, creative–analytical) | 1 |
| has no project topic common to all members | 0.5 |

Semester project for *Introduction to Artificial Intelligence*, MSc AI in Medicine, University of Bern, 2026.

## Running it

Python 3.10 or newer (on Windows, write `py` instead of `python` if it is not found):

```
python -m pip install -r requirements.txt    # pandas, numpy, matplotlib
python -m groupify.server                    # web app on http://127.0.0.1:8000
```

The web app runs a made-up example or a survey exported from Google Forms as CSV (upload it in the page or save it as
`data/Survey_1.csv`; our own survey is not included). `python -m groupify --csv data/Survey_1.csv` does the same from
the command line, and `python -m unittest discover -s tests` runs the 90 tests.

## How it works

Groupify treats grouping as a search problem. A state is the set R of students still without a group. An action forms
one complete valid group G that contains the most constrained student left (the one with the fewest free slots), at
cost c(G). Every path from all students to none is a partition.

The heuristic H(R) = max(H_count(R), S(R)) never overestimates the cost still to come:

- S(R) charges every remaining student its cheapest share c(G)/|G| over the valid groups it can join;
- H_count(R) adds five counting bounds (technical skills, speaking, leadership, background, availability) and
  S_IP(R), the cheapest share of interests and personality.

The search runs in three steps:

1. Restricted A\* builds starting partitions quickly. It expands states by f = g + ω·H with ω > 1 and keeps only the
   30 best successors of each expansion. It runs 8 times, with ω between 2 and 6.
2. Hill climbing improves each start by swapping two students between groups, always taking the swap that lowers the
   cost most, until no swap helps. The best result becomes the upper bound UB.
3. Depth-first branch and bound searches the whole tree with H and prunes every node with g + H ≥ UB. If it finishes,
   the result is proven optimal; at its 60 s limit it returns the best partition found, never worse than hill
   climbing. It runs on several processes that share UB.

## Results

On our cohort of 44 students (181,219 valid groups), the default settings take about 90 s on a laptop
(AMD Ryzen 7 7730U):

| Step | Total cost |
|---|---|
| Restricted A\*, best of 8 starts | 22.353 |
| Hill climbing | 22.221 |
| Branch and bound, 60 s | 22.221, not proven optimal |
| Random assignment, 2,000 draws | 46.69 ± 1.64 |

Every Groupify group shares a free slot, while 85 % of random groups share none; random partitions are therefore
scored with the seven penalties only. Branch and bound proves the optimum on random subsets of up to 24 students
(27 s for 9 subsets of 16–24 students, 50 s with the counting bounds alone), but not for all 44 within minutes.

## Team

Nicolás Torres González · Mario Lobo Alonso · Maria Vives Ferrer · Ali Samaris · Edrinë Krasniqi · Jorge Martínez Gómez
