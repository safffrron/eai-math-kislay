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

# ledger.json is written by whichever machine ran the sweep. Curated commentary
# lives here in code instead, so nobody has to hand-edit the generated JSON --
# that is what made the two diverge and produced a merge conflict.
CURATED_NOTES: dict[str, str] = {
    "bf16": "reference; greedy + repetition_penalty=1.10",
    "bf16-greedy-nopenalty": "same weights, no penalty — decoding alone cost 33 pts",
    "w16": "identity check: quantize/save/eval path is lossless",
    "mlp4": "Red Hat's recipe (GDN untouched). No loss vs w16.",
    "mlp4_attn4": "full_attn@4 costs 21 pts for 0.44 GB — worst trade found",
    "mlp4_lin8": "linear_attn@8 free on top of attn@4 — GDN survives INT8",
    "all4_lin8": "embed@4 free (−3 pts = noise) for 0.94 GB",
    "mlp4_lin4": "linear_attn@4 = cliff",
    "all4": "acc|finished still 1.000 — the loss is pure truncation",
    "mlp3_lin8": "mlp@3 = cliff",
    "mlp3_lin4": "98% truncated, yet acc|finished still 1.000",
    "all3": "collapsed",
    "mlp2_lin8": "distinct failure: gibberish, stops at 1k tokens, 0% parse",
    # round 2 — full_attn held at 8 to stop charging its damage to linear_attn
    "m4l16a16e4": "embed@4 free; GDN and attention untouched",
    "m4l8a16e4": "linear_attn@8 free AGAIN (+0.010) for −1.00 GB",
    "m4l8a8e8": "**best accuracy** — 3.14 GB at 0.890, i.e. w16 within noise",
    "m4l8a8e4": "**best size at usable accuracy**; acc|finished 0.988, loss is all truncation",
    "m4l4a8e4": "GDN cliff confirmed between 8 and 4 bits",
    "m3l8a8e4": "MLP cliff confirmed between 4 and 3 bits",
    # round 3 — decoding retuned per config, and finer groups tested
    "m4l8a8e4_rp12": "**BEST**: 2.83 GB at w16 accuracy. rp=1.20 not 1.10 — zero bytes",
    "m4l8a8e4_g64": "g=64 does not help (−0.030) and costs +0.06 GB",
    "m4l8a16e4_g64": "g=64 does not help (−0.080)",
    "m4l8a8e8_g64": "g=64 flat (+0.010) for +0.07 GB — finer groups rejected",
    "m4l6a8e4_g64": "linear_attn@6; promising at 2.64 GB, worth a g=128 + rp=1.20 rerun",
    # round 4 — decoding retuned to rp=1.20 throughout
    "m4l6a8e8_rp12": "**BEST OVERALL** 2.89 GB / 0.920 — within noise of bf16 (0.950)",
    "m4l5a8e4_rp12": "2.45 GB / 0.860 — GDN survives 5 bits; best small point so far",
    "m4l6a8e4_rp12": "2.57 GB / 0.840 — embed@4 costs ~8 pts here vs embed@8",
    "m4l4a8e4_rp12": "0.670 -> 0.750 purely from retuning the penalty",
}

HEADER = """# Results ledger

One row per **checkpoint**. Sweeps and ablations live in `experiments/`; this is
only the milestone numbers.

Auto-generated. `experiments/ledger.json` is written by whichever machine runs
the sweep — **never hand-edit it**, or it will conflict on the next pull.
Commentary is curated in `CURATED_NOTES` in `src/eaimath/ledger.py`.

Eval protocol: `gate` (MATH-500 levels 4-5, n=100), 32,768-token cap, greedy with
`repetition_penalty=1.10`. Size is the **analytic** compressed size from the
quantization recipe, not bytes on disk (the restored checkpoint is always bf16).

Noise floor is ~±5 points unpaired; use `scripts/05_compare_runs.py` for paired
McNemar before believing a small delta.

"""

COLUMNS = [
    ("checkpoint", "checkpoint", "<28", "s"),
    ("%", "pct", ">6", ".1f"),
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
    """Group by submission bucket, best accuracy first inside each."""
    from .buckets import BUCKETS, classify, describe, pct_of_original

    for row in rows:
        row["pct"] = pct_of_original(row["size_gb"]) if row.get("size_gb") else None

    head = "| " + " | ".join(name for name, *_ in COLUMNS) + " |"
    align = "|" + "|".join(
        "--:" if fmt != "s" else ":--" for _, _, _, fmt in COLUMNS
    ) + "|"

    lines = [HEADER, "```", describe(), "```", ""]

    for bucket in BUCKETS:
        members = [r for r in rows if classify(r.get("size_gb")) is bucket]
        members.sort(key=lambda r: -(r["accuracy"] if r["accuracy"] is not None else -1))
        best = members[0] if members and members[0]["accuracy"] is not None else None
        lines.append(
            f"### Bucket {bucket.name} — {bucket.label} "
            f"({bucket.low_gb:.2f}–{bucket.high_gb:.2f} GB)"
        )
        lines.append("")
        if best:
            lines.append(
                f"**Current best: {best['accuracy']:.3f}** — `{best['checkpoint']}` "
                f"at {best['size_gb']:.2f} GB. Ceiling is {bucket.high_gb:.2f} GB; "
                f"there is no reward for coming in under it."
            )
        else:
            lines.append("**No viable candidate yet.**")
        lines.append("")
        if members:
            lines += [head, align]
            lines += [_row_line(r) for r in members]
        lines.append("")

    oversize = [r for r in rows if classify(r.get("size_gb")) is None]
    if oversize:
        oversize.sort(key=lambda r: r["size_gb"] or 0)
        lines += [
            "### Too large to submit (>40%) — reference points only", "",
            head, align, *[_row_line(r) for r in oversize], "",
        ]
    return "\n".join(lines) + "\n"


def _row_line(row: dict[str, Any]) -> str:
    cells = []
    for _, key, _, fmt in COLUMNS:
        value = row.get(key)
        if value is None:
            cells.append("—")
        elif key == "notes":
            cells.append(CURATED_NOTES.get(row["checkpoint"], str(value or "")) or "—")
        elif fmt == "s":
            cells.append(str(value) or "—")
        else:
            cells.append(f"{value:{fmt}}")
    return "| " + " | ".join(cells) + " |"


def _render_flat(rows: list[dict[str, Any]]) -> str:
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
            elif key == "notes":
                cells.append(CURATED_NOTES.get(row["checkpoint"], str(value or "")) or "—")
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
