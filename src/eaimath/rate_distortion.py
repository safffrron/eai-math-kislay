"""Exact-byte utilities for monotone rate--distortion allocation."""

from __future__ import annotations

import math
import heapq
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

    # Only one next upgrade per item is eligible at a time. The original
    # implementation rebuilt and scanned that full set after buying every
    # individual upgrade: O(items * upgrades), which becomes effectively
    # quadratic for Round 14's 280k row blocks. A heap preserves the exact
    # greedy ordering in O((items + upgrades) log items).
    name_rank = {name: rank for rank, name in enumerate(sorted(ordered))}
    heap: list[tuple[float, float, int, int, str, int]] = []

    def push_next(name: str) -> None:
        current_index = index[name]
        rows = ordered[name]
        if current_index + 1 >= len(rows):
            return
        current = rows[current_index]
        target = rows[current_index + 1]
        added = target.bytes - current.bytes
        gain = current.distortion - target.distortion
        if added <= 0 or gain <= 0:
            return
        # This is the min-heap inverse of the old max tuple:
        # (gain / added, gain, -added, name).
        heapq.heappush(
            heap,
            (-gain / added, -gain, added, -name_rank[name], name, current_index + 1),
        )

    for name in ordered:
        push_next(name)

    while heap:
        _ratio, _gain, added, _rank, winner, target_index = heapq.heappop(heap)
        if total + added > budget:
            # Total never decreases, so this upgrade (and its dependent chain)
            # can never fit later. Smaller independent upgrades remain eligible.
            continue
        total += added
        index[winner] = target_index
        push_next(winner)

    selected = {name: ordered[name][position] for name, position in index.items()}
    return selected, total
