"""Tiny bitmask helpers. Sets of students and sets of time slots are Python ints."""
from __future__ import annotations

from typing import Iterable


def members(mask: int) -> list[int]:
    """Indices of the set bits of `mask`, ascending."""
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out


def popcount(mask: int) -> int:
    """Number of set bits (students in a set, slots in a mask)."""
    return mask.bit_count()


def mask_of(indices: Iterable[int]) -> int:
    """Bitmask with the given bit indices set."""
    m = 0
    for i in indices:
        m |= 1 << i
    return m
