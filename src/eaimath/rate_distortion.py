"""Exact-byte utilities for monotone rate--distortion allocation."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Choice:
    bits: int
    bytes: int
    distortion: float


def quantized_bytes(shape: tuple[int, ...], bits: int, group_size: int = 128) -> int:
    numel = math.prod(shape)
    if bits >= 16 or len(shape) < 2:
        return numel * 2
    group = group_size if group_size > 0 and shape[-1] % group_size == 0 else shape[-1]
    groups = math.ceil(numel / group)
    return math.ceil(numel * bits / 8) + groups * 2


def allocate(
    options: dict[str, list[Choice]],
    budget: int,
) -> tuple[dict[str, Choice], int]:
    """Greedily buy monotone next upgrades by distortion reduction per byte."""
    if not options:
        raise ValueError("no rate--distortion options")
    ordered = {
        name: sorted(rows, key=lambda row: (row.bytes, row.distortion))
        for name, rows in options.items()
    }
    if any(not rows for rows in ordered.values()):
        raise ValueError("every tensor requires at least one choice")
    index = {name: 0 for name in ordered}
    total = sum(rows[0].bytes for rows in ordered.values())
    if total > budget:
        raise ValueError(f"minimum representation is {total:,} bytes, over budget {budget:,}")

    while True:
        upgrades = []
        for name, rows in ordered.items():
            current_index = index[name]
            if current_index + 1 >= len(rows):
                continue
            current = rows[current_index]
            target = rows[current_index + 1]
            added = target.bytes - current.bytes
            if added <= 0 or total + added > budget:
                continue
            gain = current.distortion - target.distortion
            if gain <= 0:
                continue
            upgrades.append((gain / added, gain, -added, name))
        if not upgrades:
            break
        _, _, neg_added, winner = max(upgrades)
        total += -neg_added
        index[winner] += 1

    selected = {name: ordered[name][position] for name, position in index.items()}
    return selected, total
