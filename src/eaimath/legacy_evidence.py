"""Historical JSON readers and R17–22 checkpoint metrics (32768 tokens, rp1.20).

These preserve historical collector semantics, including missing-file handling.
Do not use this fixed naming convention for newer evaluation policies.
"""

import json
import math
from pathlib import Path


def load(path: Path) -> dict | None:
    """A missing historical report is normal; malformed JSON is not."""
    return json.loads(path.read_text()) if path.is_file() else None


def deepest_summary(root: Path, tag: str, tiers) -> tuple[str, dict, dict] | None:
    """Highest available evaluation tier, following the collector's own order."""
    for suffix, label in reversed(tiers):
        payload = load(root / f"{tag}_{suffix}_t32768_rp120" / "summary.json")
        if payload:
            return label, payload["overall"], payload.get("by_source", {})
    return None


def predictions(root: Path, tag: str) -> dict[str, bool] | None:
    path = root / f"{tag}_checkpoint_t32768_rp120" / "generations.jsonl"
    if not path.is_file():
        return None
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rows[str(row["example_id"])] = bool(row["correct"])
    return rows


def exact_binomial(left: int, right: int) -> float:
    n = left + right
    if not n:
        return 1.0
    low = min(left, right)
    return min(1.0, 2 * sum(math.comb(n, index) for index in range(low + 1)) / 2**n)


def paired(left_root: Path, left_tag: str, right_root: Path, right_tag: str) -> dict | None:
    left, right = predictions(left_root, left_tag), predictions(right_root, right_tag)
    if left is None or right is None or set(left) != set(right):
        return None
    left_only = sum(left[key] and not right[key] for key in left)
    right_only = sum(right[key] and not left[key] for key in left)
    return {
        "left_only": left_only,
        "right_only": right_only,
        "discordant": left_only + right_only,
        "p": exact_binomial(left_only, right_only),
    }
