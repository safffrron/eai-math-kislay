"""The results ledger: one row per checkpoint, not per experiment.

`experiments/` accumulates every sweep and ablation. This is the short list —
milestone checkpoints and their scores — so the state of the project can be read
at a glance. `experiments/ledger.json` is the source of truth; `RESULTS.md` is
regenerated from it so the two can never disagree.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

LEDGER_JSON = Path("experiments/ledger.json")
RESULTS_MD = Path("RESULTS.md")

HEADER = """# Results ledger

One row per **checkpoint**. Sweeps and ablations live in `experiments/`; this is
only the milestone numbers.

Auto-generated from `experiments/ledger.json` — edit that, or use
`ledger.record(...)`, rather than editing this file.

Eval protocol: `gate` (MATH-500 levels 4-5, n=100), 32,768-token cap, greedy with
`repetition_penalty=1.10`. Size is the **analytic** compressed size from the
quantization recipe, not bytes on disk (the restored checkpoint is always bf16).

Noise floor is ~±5 points unpaired; use `scripts/05_compare_runs.py` for paired
McNemar before believing a small delta.

"""

COLUMNS = [
    ("checkpoint", "checkpoint", "<28", "s"),
    ("size GB", "size_gb", ">8", ".2f"),
    ("bpw", "bits_per_weight", ">6", ".2f"),
    ("acc", "accuracy", ">6", ".3f"),
    ("trunc", "truncation_rate", ">7", ".3f"),
    ("mean tok", "mean_generated_tokens", ">9", ".0f"),
    ("notes", "notes", "<", "s"),
]


def load() -> list[dict[str, Any]]:
    if not LEDGER_JSON.exists():
        return []
    return json.loads(LEDGER_JSON.read_text())


def record(
    checkpoint: str,
    *,
    size_gb: float,
    bits_per_weight: float,
    summary: dict[str, Any],
    notes: str = "",
    run_name: str = "",
) -> None:
    """Upsert one checkpoint's result and regenerate RESULTS.md."""
    rows = [r for r in load() if r["checkpoint"] != checkpoint]
    rows.append(
        {
            "checkpoint": checkpoint,
            "size_gb": size_gb,
            "bits_per_weight": bits_per_weight,
            "accuracy": summary.get("accuracy"),
            "truncation_rate": summary.get("truncation_rate"),
            "mean_generated_tokens": summary.get("mean_generated_tokens"),
            "notes": notes,
            "run_name": run_name,
        }
    )
    rows.sort(key=lambda r: -(r["size_gb"] or 0))

    LEDGER_JSON.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_JSON.write_text(json.dumps(rows, indent=2))
    RESULTS_MD.write_text(render(rows))


def render(rows: list[dict[str, Any]]) -> str:
    head = "| " + " | ".join(name for name, *_ in COLUMNS) + " |"
    align = "|" + "|".join(
        "--:" if fmt != "s" else ":--" for _, _, _, fmt in COLUMNS
    ) + "|"

    lines = [HEADER, head, align]
    baseline = next((r for r in rows if r["checkpoint"] == "bf16"), None)

    for row in rows:
        cells = []
        for _, key, _, fmt in COLUMNS:
            value = row.get(key)
            if value is None:
                cells.append("—")
            elif fmt == "s":
                cells.append(str(value) or "—")
            else:
                cells.append(f"{value:{fmt}}")
        line = "| " + " | ".join(cells) + " |"
        lines.append(line)

    if baseline and baseline.get("accuracy") is not None:
        lines.append("")
        lines.append(
            f"Baseline for deltas: **bf16 = {baseline['accuracy']:.3f} acc, "
            f"{baseline['truncation_rate']:.3f} trunc, "
            f"{baseline['mean_generated_tokens']:.0f} tokens, "
            f"{baseline['size_gb']:.2f} GB**."
        )
    return "\n".join(lines) + "\n"
