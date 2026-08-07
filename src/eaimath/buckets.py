"""Submission buckets — three per week, scored on accuracy *within* a band.

The leaderboard ranks by accuracy inside each compression band, not on the
size/accuracy frontier. That inverts the optimization: there is **no reward for
being smaller than your bucket allows**, so every submission should sit as close
to its upper size limit as it can. A 2.0 GB model and a 3.3 GB model compete on
equal terms in bucket C; the 3.3 GB one simply gets more bits to spend.

Three bands × two tracks = six submissions selected at the end of each week.
"""

from __future__ import annotations

from dataclasses import dataclass

# Conservative denominator: the text-only weight budget we actually compress.
# If the graders measure against the full HF repo (9.31 GB, vision tower
# included) every limit below is ~11% more generous -- worth confirming, but
# aiming at the tighter number can only be safe.
ORIGINAL_GB = 8.412
ORIGINAL_GB_FULL_REPO = 9.313


@dataclass(frozen=True)
class Bucket:
    name: str
    label: str
    low_pct: float
    high_pct: float

    @property
    def low_gb(self) -> float:
        return self.low_pct / 100 * ORIGINAL_GB

    @property
    def high_gb(self) -> float:
        return self.high_pct / 100 * ORIGINAL_GB

    @property
    def target_gb(self) -> float:
        """Where a submission should aim: just under the ceiling."""
        return self.high_gb * 0.98

    @property
    def bits_per_weight(self) -> tuple[float, float]:
        return (16 * self.low_pct / 100, 16 * self.high_pct / 100)


BUCKETS: tuple[Bucket, ...] = (
    Bucket("A", "≤10%", 0.0, 10.0),
    Bucket("B", "10–20%", 10.0, 20.0),
    Bucket("C", "20–40%", 20.0, 40.0),
)

BY_NAME = {b.name: b for b in BUCKETS}


def classify(size_gb: float | None) -> Bucket | None:
    """Which bucket a checkpoint qualifies for, or None if it is too large."""
    if size_gb is None:
        return None
    pct = 100 * size_gb / ORIGINAL_GB
    for bucket in BUCKETS:
        if bucket.low_pct <= pct < bucket.high_pct:
            return bucket
    return None


def pct_of_original(size_gb: float) -> float:
    return 100 * size_gb / ORIGINAL_GB


def describe() -> str:
    lines = [
        f"{'bucket':<8}{'band':<10}{'size range':>18}{'bits/weight':>14}{'aim for':>10}",
        "-" * 60,
    ]
    for b in BUCKETS:
        lo, hi = b.bits_per_weight
        lines.append(
            f"{b.name:<8}{b.label:<10}{f'{b.low_gb:.2f}–{b.high_gb:.2f} GB':>18}"
            f"{f'{lo:.2f}–{hi:.2f}':>14}{b.target_gb:>9.2f} GB"
        )
    lines.append("")
    lines.append(
        f"Scored on accuracy within a band, so aim at the ceiling — being "
        f"smaller earns nothing.\nDenominator: {ORIGINAL_GB} GB (text-only). "
        f"If graders use the full repo ({ORIGINAL_GB_FULL_REPO} GB) every limit "
        f"is ~11% looser."
    )
    return "\n".join(lines)
