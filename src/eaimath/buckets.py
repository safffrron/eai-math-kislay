"""Legacy research-band accounting, retained for historical ledger compatibility.

These constants and strict-upper-bound semantics predate the current grader.
They are NOT submission eligibility certification or a specification of the
leaderboard's reward formula. Current packages use week5_container.CEILINGS
for conservative building; the official evaluator's size_frac is authoritative.
Do not change old ledger classification silently during repository cleanup.
"""

from __future__ import annotations

from dataclasses import dataclass

# Historical denominator estimates; retained rather than rewriting old records.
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
        f"Legacy research denominator: {ORIGINAL_GB} GB; historical full-repo "
        f"estimate: {ORIGINAL_GB_FULL_REPO} GB. Not current TA eligibility. "
        "Use actual package bytes and the official size_frac for submission."
    )
    return "\n".join(lines)
