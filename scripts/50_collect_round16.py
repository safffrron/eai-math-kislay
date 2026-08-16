#!/usr/bin/env python3
"""Print the paste-ready evidence block for Round 16."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files

ROUND = "r16_physical_causal"
ROOT = Path("experiments/rounds") / ROUND
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|fallback|ABORT|FAILED", re.I)
CANDIDATES = (
    ("c_physical_raw_seed1501", "C-physical"),
    ("c_physical_pow2_seed1501", "C-physical"),
    ("b_base_seed0", "B-physical"),
    ("b_base_seed1505", "B-physical"),
    ("b_adapt_uniform_bf16", "diagnostic"),
    ("b_adapt_uniform_seed0", "B-physical"),
)
TIERS = (("signal_n30", "n=30"), ("gate", "n=100"), ("checkpoint", "n=560"))


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def deepest(tag: str):
    for suffix, label in reversed(TIERS):
        payload = load(ROOT / f"{tag}_{suffix}_t32768_rp120" / "summary.json")
        if payload:
            return label, payload["overall"]
    return None


def predictions(tag: str) -> dict[str, bool] | None:
    path = ROOT / f"{tag}_checkpoint_t32768_rp120" / "generations.jsonl"
    if not path.is_file():
        return None
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rows[str(row["example_id"])] = bool(row["correct"])
    return rows


def paired(left: str, right: str) -> str | None:
    a, b = predictions(left), predictions(right)
    if a is None or b is None or set(a) != set(b):
        return None
    left_only = sum(a[key] and not b[key] for key in a)
    right_only = sum(b[key] and not a[key] for key in a)
    return f"{left} only={left_only}; {right} only={right_only}; discordant={left_only + right_only}"


def main() -> None:
    print("ROUND 16 EVIDENCE")
    print("design: 2 physical C scale codecs + 2 unchanged B seed controls + pre/post-GPTQ adaptation isolation")
    header = (
        f"{'candidate':<34}{'role':>12}{'tier':>8}{'n':>6}{'acc':>8}"
        f"{'parse':>8}{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}"
    )
    print(header)
    print("-" * len(header))
    for tag, role in CANDIDATES:
        result = deepest(tag)
        if result is None:
            print(f"{tag:<34}{role:>12}{'MISSING':>49}")
            continue
        tier, metrics = result
        finished = metrics.get("accuracy_when_finished")
        fin = "—" if finished is None else f"{finished:.3f}"
        print(
            f"{tag:<34}{role:>12}{tier:>8}{metrics['num_examples']:>6}"
            f"{metrics['accuracy']:>8.3f}{metrics['parse_rate']:>8.3f}"
            f"{metrics['truncation_rate']:>8.3f}"
            f"{metrics['mean_generated_tokens']:>11.0f}{fin:>10}"
        )
        artifact = load(ROOT / f"live-{tag}-artifact.json")
        if artifact:
            size = artifact.get("disk_bytes")
            scale = artifact.get("scale_normalization")
            if scale is not None:
                print(
                    f"  physical bytes {size:,}; tensor bytes {artifact['tensor_bytes']:,}; "
                    f"scale normalization {scale}; max source error "
                    f"{artifact.get('max_abs_repack_error', 0):.8g}; max scale error "
                    f"{artifact.get('max_abs_scale_storage_error', 0):.8g}"
                )
            else:
                print(
                    f"  physical bytes {size:,}; lossless saving "
                    f"{artifact.get('lossless_savings_bytes', 0):,}; "
                    f"GPTQ seed {artifact.get('source_gptq_seed', 'see source config')}"
                )

    print("\nPAIRED FLIPS")
    comparisons = (
        ("c_physical_raw_seed1501", "c_physical_pow2_seed1501"),
        ("b_base_seed0", "b_base_seed1505"),
        ("b_adapt_uniform_bf16", "b_adapt_uniform_seed0"),
        ("b_base_seed0", "b_adapt_uniform_seed0"),
    )
    rows = [value for pair in comparisons if (value := paired(*pair))]
    print("\n".join(rows) if rows else "checkpoint generations not yet available")

    print("\nPROGRESS")
    progress = Path(".work/r16/progress.json")
    if progress.is_file():
        state = load(progress)
        done = sum(task["status"] in {"done", "skipped"} for task in state["tasks"])
        print(f"{done}/{len(state['tasks'])} stages complete")
    else:
        print("progress state missing")

    print("\nDIAGNOSTICS")
    rows = []
    for log in round_log_files(ROUND):
        rows.extend(
            f"{log.name}:{line_number}: {line}"
            for line_number, line in enumerate(log.read_text(errors="replace").splitlines(), 1)
            if DIAGNOSTIC.search(line)
        )
    print("\n".join(rows[:180]) if rows else "none")


if __name__ == "__main__":
    main()
