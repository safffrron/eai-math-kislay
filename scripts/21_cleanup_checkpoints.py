#!/usr/bin/env python3
"""Remove only named, reproducible Round 8-11 checkpoint intermediates.

The default is a dry run. Unknown checkpoint paths are reported and retained.
The calibrated ``r08_gptq_m3l3a8e8`` source and the selected Round 10 physical
artifact are always retained because later B work depends on them.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

CHECKPOINTS = Path("checkpoints")
ROUND10 = Path("experiments/rounds/r10_extensive_ab")
REQUIRED_SOURCE = "r08_gptq_m3l3a8e8"

# These are experiment construction products, not durable evidence. Every one
# can be rebuilt from the base model, traces, scripts, and recorded config.
DISPOSABLE_EXACT = {
    "r08_source_a8e8",
    "r08_source_a6e4",
    "r08_gptq_mlp3_gar",
    "r08_gptq_mlp3_descact",
    "r08_gptq_m3l4a8e8",
    "r08_gptq_m3l4a6e4",
    "r08_vocab_healthy_c",
    "r08_share2_mean",
    "r08_share2_first",
    "r08_share4_mean",
    "r09_b0_m3l3a8e8_v30000.pt",
    "r09_b0_m3l3a8e8_v30000.pt.json",
    "r09_b0_m3l3a8e8_v30000.pt.keep_ids.json",
    "r09_b0_zero_hf",
    "r09_b0_mean_hf",
    "r09_b0_base_hf",
}
LEGACY_PREFIXES = (
    "r09_b0_zero_hf.incomplete.",
    "r09_b0_mean_hf.incomplete.",
    "r09_b0_base_hf.incomplete.",
)
ROUND10_PREFIXES = (
    "r10_b1_pf30_zero_hf",
    "r10_b2_pf36_zero_hf",
    "r10_a_delta_",
)
ROUND11_PREFIXES = ("r11_",)
B_ARTIFACTS = {
    "b1_pf30": "r10_b1_pf30000.pt",
    "b2_pf36": "r10_b2_pf36000.pt",
}
B_RUNS = (
    ("b1_pf30_gate_t32768_rp115", "b1_pf30", 1.15),
    ("b1_pf30_gate_t32768_rp120", "b1_pf30", 1.20),
    ("b1_pf30_gate_t32768_rp125", "b1_pf30", 1.25),
    ("b2_pf36_gate_t32768_rp115", "b2_pf36", 1.15),
    ("b2_pf36_gate_t32768_rp120", "b2_pf36", 1.20),
    ("b2_pf36_gate_t32768_rp125", "b2_pf36", 1.25),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform the printed deletions. Without this flag nothing changes.",
    )
    parser.add_argument(
        "--legacy-only",
        action="store_true",
        help="Restrict cleanup to Round 8/9 paths. Safe while Round 10 is active; "
        "never selects a path whose name begins with r10_ for deletion.",
    )
    return parser.parse_args()


def path_bytes(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        return path.lstat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def selected_b_tag() -> str | None:
    complete = []
    for run, tag, penalty in B_RUNS:
        summary = ROUND10 / run / "summary.json"
        if not summary.is_file():
            continue
        metrics = json.loads(summary.read_text())["overall"]
        key = (
            metrics["accuracy"],
            metrics["parse_rate"],
            -metrics["truncation_rate"],
            metrics.get("accuracy_when_finished") or 0.0,
            -abs(penalty - 1.20),
        )
        complete.append((key, tag))
    return max(complete)[1] if len(complete) == len(B_RUNS) else None


def is_disposable(name: str, selected: str | None, *, legacy_only: bool) -> bool:
    if name in DISPOSABLE_EXACT or name.startswith(LEGACY_PREFIXES):
        return True
    if legacy_only:
        return False
    if name.startswith(ROUND10_PREFIXES + ROUND11_PREFIXES):
        return True
    if selected:
        loser = B_ARTIFACTS["b2_pf36" if selected == "b1_pf30" else "b1_pf30"]
        return name in {loser, f"{loser}.json", f"{loser}.keep_ids.json"}
    return False


def remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def main() -> None:
    args = parse_args()
    if not CHECKPOINTS.is_dir():
        print("checkpoints/: absent; nothing to clean")
        return
    selected = None if args.legacy_only else selected_b_tag()
    disposable = []
    retained = []
    for path in sorted(CHECKPOINTS.iterdir()):
        size = path_bytes(path)
        if is_disposable(path.name, selected, legacy_only=args.legacy_only):
            disposable.append((path, size))
        else:
            retained.append((path, size))

    total = sum(size for _, size in disposable)
    scope = "Round 8/9 only" if args.legacy_only else "Round 8-11"
    mode = "DELETE" if args.apply else "would delete"
    print(f"scope: {scope}")
    print(f"{mode}: {len(disposable)} paths / {total / 1e9:.3f} GB")
    for path, size in disposable:
        print(f"  {size / 1e9:8.3f} GB  {path}")
    print("\nretained (required, selected, or unknown):")
    for path, size in retained:
        reason = "required B source" if path.name == REQUIRED_SOURCE else "keep/unknown"
        print(f"  {size / 1e9:8.3f} GB  {path}  [{reason}]")

    if args.apply:
        for path, _ in disposable:
            remove(path)
        print(f"\nfreed approximately {total / 1e9:.3f} GB")
    else:
        print("\ndry run only; rerun with --apply after reviewing this list")


if __name__ == "__main__":
    main()
