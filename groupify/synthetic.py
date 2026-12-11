"""Small random datasets for tests, benchmarks, screenshots and the page's "Small example".

No real survey data is used: every attribute is drawn at random from a seeded generator.
"""
from __future__ import annotations

import random

from .data import Dataset, Student

BG = ["Biomedical", "Life sciences", "Engineering", "Computing & AI", "Health & medicine"]
INTERESTS = ["Biology", "Robotics", "Sustainability", "Productivity"]


def make_synthetic(n: int = 10, seed: int = 0, p_slot: float = 0.45, alpha: int = 1,
                   anchor: str = "rarity", rho: int = 4) -> Dataset:
    """Random cohort of `n` students; each of the 21 slots is free with probability `p_slot`."""
    rng = random.Random(seed)
    students = []
    for i in range(n):
        avail = 0
        while avail == 0:
            avail = sum(1 << b for b in range(21) if rng.random() < p_slot)
        tw = rng.random()
        technical, speaking = int(rng.random() < 0.75), rng.randint(1, 5)
        bg = rng.randrange(len(BG))
        students.append(Student(
            sid=f"T{i + 1:02d}", slots=avail,
            technical=technical, speaking=speaking,
            prefers_lead=int(tw < 0.15), can_lead=int(tw < 0.7),
            background=bg,
            reserved_outgoing=rng.randint(1, 5), creative_analytical=rng.randint(1, 5),
            interests=sum(1 << j for j in range(len(INTERESTS)) if rng.random() < 0.4),
            meta={"background": BG[bg], "master": "-", "skills": "-",
                  "teamwork": "-", "gender": "-", "age": 0, "works": "-", "preference": "-"},
        ))
    return Dataset(students, list(BG), list(INTERESTS), alpha=alpha, anchor=anchor, rho=rho)
