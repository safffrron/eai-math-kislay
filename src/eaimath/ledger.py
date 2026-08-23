"""The results ledger: one row per checkpoint, not per experiment.

Storage is **one small file per checkpoint**, under `experiments/records/`.

This is the third design. A single JSON array conflicted whenever two machines
recorded anything. Append-only JSONL was better but still conflicted, because
both sides append at the same end-of-file position — verified with
`git merge-file`, which reported a conflict even though the two added rows were
different. One file per checkpoint is the version that actually works: two
machines recording different checkpoints create different files, which git
merges without even noticing. Recording the *same* checkpoint twice still
conflicts, and should — that is a real collision.

`docs/generated/RESULTS.md` is a **build artifact and is gitignored**, fully
derived from these records. Rebuild or print it with `python scripts/results.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RECORDS = Path("experiments/records")  # one JSON file per checkpoint
RESULTS_MD = Path("docs/generated/RESULTS.md")  # derived, gitignored

# Commentary lives in code so nobody has to hand-edit a generated file.
# The reference every result is quoted against. It must be a row that a run
# directory can produce: the previous reference claimed 0.950 at rp=1.10, matched
# no run on any machine, and disagreed with both measurements that did exist.
BASELINE = "bf16_rp120"

CURATED_NOTES: dict[str, str] = {
    "bf16_rp120": "**REFERENCE** bf16 at its actual optimum, rp=1.20. acc|finished 1.000",
    "bf16_rp110": "bf16 at rp=1.10 — identical to w16 on all three metrics, so the "
                  "quantize/save/load path is exactly lossless",
    "bf16-greedy-nopenalty": "same weights, no penalty — decoding is worth ~+30 pts",
    "w16": "identity check: quantize/save/eval path is lossless",
    "mlp4": "Red Hat's recipe (GDN untouched). No loss vs w16.",
    "mlp4_attn4": "full_attn@4 costs 21 pts for 0.44 GB — worst trade found",
    "mlp4_lin8": "linear_attn@8 free on top of attn@4 — GDN survives INT8",
    "all4_lin8": "embed@4 looked free here (−3 pts); round 4 revised this",
    "mlp4_lin4": "linear_attn@4 cliff — later shown to be a full_attn@4 artifact",
    "all4": "acc|finished 1.000 — the loss is pure truncation",
    "mlp3_lin8": "mlp@3 cliff (RTN; untested with a calibrated quantizer)",
    "mlp3_lin4": "98% truncated, yet acc|finished still 1.000",
    "all3": "collapsed — this is the RTN row of the published recovery ladder",
    "mlp2_lin8": "distinct failure: gibberish, stops at 1k tokens, 0% parse",
    "m4l16a16e4": "embed@4 free here; GDN and attention untouched",
    "m4l8a16e4": "linear_attn@8 free AGAIN (+0.010) for −1.00 GB",
    "m4l8a8e8": "3.14 GB / 0.890 at rp=1.10",
    "m4l8a8e4": "acc|finished 0.988 — the 8 pt gap was all truncation",
    "m4l4a8e4": "GDN@4 at rp=1.10",
    "m3l8a8e4": "MLP cliff between 4 and 3 bits (RTN)",
    "m4l8a8e4_rp12": "2.83 GB at w16 accuracy — rp=1.20 not 1.10, zero bytes",
    "m4l8a8e4_g64": "g=64 does not help (−0.030) and costs +0.06 GB",
    "m4l8a16e4_g64": "g=64 does not help (−0.080)",
    "m4l8a8e8_g64": "g=64 flat (+0.010) for +0.07 GB — finer groups rejected",
    "m4l6a8e4_g64": "linear_attn@6 at g=64",
    "m5l6a8e4_rp12": "**BEST OVERALL** 2.86 GB / 0.950 = bf16 exactly, 2.94x, fewer tokens than bf16",
    "m5l6a8e8_rp12": "3.18 GB / 0.950 — same score as embed@4 above: embed is free once mlp is 5",
    "m4l8a8e8_rp12": "0.890 → 0.920 from rp alone; mlp@4 caps out here regardless of the other bits",
    "m4l6a8e8_rp12": "2.89 GB / 0.920 — superseded by m5l6a8e4: fewer bytes AND 3 pts more",
    "m4l5a8e4_rp12": "2.45 GB / 0.860 — GDN survives 5 bits",
    "m4l6a8e4_rp12": "2.57 GB / 0.840 — embed@4 costs ~8 pts vs embed@8 here",
    "m4l4a8e4_rp12": "0.670 → 0.750 purely from retuning the penalty",
    # Round 7 — the overnight sweep on buckets A and B.
    "all3_rp13": "rp=1.30 made truncation WORSE (1.000) — past the useful range",
    "all3_rp14": "trunc 0.900, still 0.000 — finishing more does not mean answering",
    "all3_rp15": "trunc 0.660 and tokens −23%, accuracy STILL 0.000. Law 1 breaks here",
    "m3l6a8e8_rp12": "mlp@3, everything else healthy: **0.300** — damaged, NOT dead",
    "m3l6a8e8_rp135": "same weights at rp=1.35: 0.300 → 0.030. The penalty optimum has a ceiling",
    "m3l3a8e8_rp12": "0.000 — adding GDN@3 on top of mlp@3 is what actually kills it",
    "m3l3a8e8_g64_rp12": "g=64 does not rescue 3-bit either — 0.000",
    "m4l6a8e4_rp12_sh2": "2x MLP sharing, no recovery: 0.000. Even the gentle factor collapses",
    "m4l6a8e4_rp12_sh4": "4x MLP sharing, no recovery: 0.000 at trunc 0.46 — finishes, wrong",
    "m5l6a8e4_rp12_v64k": "INVALID — probe read the wrong JSON key and kept only ~4k tokens",
    "m5l6a8e4_rp12_v32k": "INVALID — same bug as the 64k row",
    # Round 8 — calibrated GPTQ and clean BF16 sharing controls.
    "gptq_mlp3_gar_rp12": "GPTQ MLP@3 with GAR: 0.870; 3-bit weights are healthy under calibration",
    "gptq_mlp3_descact_rp12": "GPTQ MLP@3 with desc_act: ties GAR at 0.870",
    "gptq_m3l4a8e8_gar_rp12": "**BEST GPTQ PROBE** 2.36 GB / 0.910; only 3 pts below re-measured bf16",
    "gptq_m3l4a6e4_gar_rp12": "1.97 GB / 0.860; +30k vocab projects to 1.678 GB but leaves only 4 MB slack",
    "gptq_m3l3a8e8_gar_rp12": "**B PRECURSOR** exact RTN recipe rose 0.000→0.860; +30k vocab projects to 1.664 GB",
    "w16_sh2_mean_rp12": "BF16 2x MLP sharing, mean init: 0.000. Quantization was not the cause",
    "w16_sh2_first_rp12": "BF16 2x MLP sharing, first init: finishes 77%, still 0.000",
    "w16_sh4_mean_rp12": "BF16 4x MLP sharing, mean init: 0.000; untrained sharing closed",
    # Round 9 — physical Bucket-B artifact and embedding-row controls.
    "b0_zero_rp12": "**PHYSICAL B CANDIDATE** 1.664 GB / 0.780; exact GPTQ codes + 30k stored rows",
    "b0_zero_checkpoint_rp12": "same physical B0 on n=560: 0.786, acc|finished 0.971",
    "b0_zero_nomask_n30_rp12": "n=30 deployment control without an explicit output keep-set: ties zero fill",
    "b0_mean_n30_rp12": "submission-valid mean omitted-row fill: no gain over zero on n=30",
    "b0_base_n30_rp12": "INVALID diagnostic: original omitted rows improve 0.767→0.833 on n=30",
    # Round 10 — B vocabulary/decoding plateau and A delta-sharing capacity.
    "r10_b1_pf30_rp115": "30k problem-first physical B, rp=1.15: pure termination loss",
    "r10_b1_pf30_rp120": "30k problem-first physical B, rp=1.20; no material gain over Round 9",
    "r10_b1_pf30_rp125": "30k physical B over-penalized: 0.800→0.670",
    "r10_b2_pf36_rp115": "36k problem-first physical B, rp=1.15",
    "r10_b2_pf36_rp120": "**ROUND 10 GATE WINNER** 1.680 GB / 0.810; must defer to n=560",
    "r10_b2_pf36_rp125": "lower truncation, but acc|finished collapses 0.988→0.860",
    "r10_b2_pf36_checkpoint_rp120": "**PHYSICAL B FRONTIER** n=560 0.787: one problem above Round 9, effectively tied",
    "r10_a_delta_f2_r64_n30": "factor 2/rank 64 delta sharing: finishes 43%, still 0/30",
    "r10_a_delta_f8_r64_n30": "factor 8/rank 64 delta sharing: 100% truncation, 0/30",
    "r10_a_delta_f8_r32_n30": "factor 8/rank 32 delta sharing: 100% truncation, 0/30",
    "r10_a_delta_f8_r16_n30": "factor 8/rank 16 size endpoint: 100% truncation, 0/30",
    # Round 12 — learned cross-band transfer and creative controls.
    "r12_short2500_c_checkpoint": "**NEW C FRONTIER** short2500 + m5l6a8e4: n=560 0.916",
    "r12_balanced6000_c_checkpoint": "balanced learned source: healthy 0.914, below short2500",
    "r12_balanced6000_gauge_c_checkpoint": "gauge cuts truncation but trades conditional correctness; accuracy stays 0.914",
    "r12_short2500_gauge_c_checkpoint": "exact SwiGLU gauge control: 0.909 vs ordinary short C 0.916",
    "r12_hadamard_c_checkpoint": "fixed-transform codec: 0.887; rejected",
    "r12_paro_int4_checkpoint": "public Paro method control: 0.886 and repository outside C",
    "r12_short2500_b_zero_checkpoint": "short-source physical B zero fill: n=560 0.814",
    "r12_short2500_b_token_checkpoint": "**NEW B FRONTIER** token predictor: n=560 0.834 vs zero 0.814",
}

HEADER = """# Results ledger

One row per **checkpoint**. Sweeps and ablations live in `experiments/`.

**Generated file — do not edit.** Rebuild with `python scripts/results.py`.
Source of truth is one file per checkpoint under `experiments/records/`, so two
machines recording different results never touch the same file.

Eval: `gate` (MATH-500 levels 4-5, n=100), 32,768-token cap, greedy. Size is the
compressed size from the quantization recipe; `pack.py` verifies those are real
bytes to 0.0%.

Noise floor ~±5 points unpaired — use `scripts/05_compare_runs.py` for paired
McNemar before believing a small delta.

"""

COLUMNS = [
    ("checkpoint", "checkpoint", "s"),
    ("size GB", "size_gb", ".2f"),
    ("bpw", "bits_per_weight", ".2f"),
    ("acc", "accuracy", ".3f"),
    ("trunc", "truncation_rate", ".3f"),
    ("mean tok", "mean_generated_tokens", ".0f"),
    ("notes", "notes", "s"),
]


def load() -> list[dict[str, Any]]:
    """Every recorded checkpoint, largest first."""
    if not RECORDS.exists():
        return []
    rows = [json.loads(p.read_text()) for p in sorted(RECORDS.glob("*.json"))]
    return sorted(rows, key=lambda r: -(r.get("size_gb") or 0))


def _safe_name(checkpoint: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in checkpoint)


def record(
    checkpoint: str,
    *,
    size_gb: float,
    bits_per_weight: float,
    summary: dict[str, Any],
    notes: str = "",
    run_name: str = "",
    suite: str = "gate",
) -> None:
    """Write one checkpoint's result to its own file.

    ``suite`` is part of the identity, not decoration. The same recipe evaluated
    on `gate` (n=100) and on `checkpoint` (n=560) produces two different numbers,
    and without this they collide on one filename -- the second silently
    replacing the first in a table whose header promises every row is `gate`.
    Callers must fold the suite into ``checkpoint`` for anything but `gate`.
    """
    RECORDS.mkdir(parents=True, exist_ok=True)
    row = {
        "checkpoint": checkpoint,
        "suite": suite,
        "size_gb": size_gb,
        "bits_per_weight": bits_per_weight,
        "accuracy": summary.get("accuracy"),
        "truncation_rate": summary.get("truncation_rate"),
        "mean_generated_tokens": summary.get("mean_generated_tokens"),
        "notes": notes,
        "run_name": run_name,
    }
    (RECORDS / f"{_safe_name(checkpoint)}.json").write_text(json.dumps(row, indent=2))


def render(rows: list[dict[str, Any]]) -> str:
    head = "| " + " | ".join(name for name, *_ in COLUMNS) + " |"
    align = "|" + "|".join(":--" if f == "s" else "--:" for _, _, f in COLUMNS) + "|"
    lines = [HEADER, head, align]

    for row in rows:
        cells = []
        for _, key, fmt in COLUMNS:
            value = row.get(key)
            if key == "notes":
                cells.append(CURATED_NOTES.get(row["checkpoint"], str(value or "")) or "—")
            elif value is None:
                cells.append("—")
            elif fmt == "s":
                cells.append(str(value))
            else:
                cells.append(f"{value:{fmt}}")
        lines.append("| " + " | ".join(cells) + " |")

    baseline = next((r for r in rows if r["checkpoint"] == BASELINE), None)
    if baseline and baseline.get("accuracy") is not None:
        lines += [
            "",
            f"Baseline: **bf16 = {baseline['accuracy']:.3f} acc, "
            f"{baseline['truncation_rate']:.3f} trunc, "
            f"{baseline['mean_generated_tokens']:.0f} tokens, "
            f"{baseline['size_gb']:.2f} GB** "
            f"(`{BASELINE}`, greedy + repetition_penalty=1.20 — bf16's actual optimum).",
        ]
    return "\n".join(lines) + "\n"


def write_results_md() -> Path:
    RESULTS_MD.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_MD.write_text(render(load()))
    return RESULTS_MD
