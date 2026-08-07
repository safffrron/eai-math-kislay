#!/usr/bin/env python3
"""Sort experiments/ into rounds. Idempotent — safe to re-run any time.

Thirty-odd sibling directories with names like `quant_gate_m4l8a16e4_g64` carry
no information about *when* or *why* they were run, so the only way to find the
round-2 results was to already know which names belonged to round 2. This maps
each run to the round that produced it, once, in code.

New runs land in the right place automatically: `06_quant_sweep.py --round NAME`
writes straight into `experiments/rounds/NAME/`, and each preset declares its
round in `07_make_checkpoint.py:PRESET_ROUND`.

    python scripts/organize_experiments.py            # show the plan
    python scripts/organize_experiments.py --apply    # do it

`experiments/records/` is deliberately left where it is: it is the merge-safe
ledger every machine writes to, and moving it would break the one thing that
currently never conflicts.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

EXPERIMENTS = Path("experiments")
ROUNDS = EXPERIMENTS / "rounds"

# Left where they are. `records` is the ledger; `rounds` is the destination.
LEAVE_ALONE = {"records", "rounds", "logs"}

# Run-name prefix -> round. Longest prefix wins, so a specific run can be pulled
# out of the bucket its prefix would otherwise put it in.
ROUND_MAP: list[tuple[str, str]] = [
    ("00_model_inspection", "r00_baseline"),
    ("baseline_bf16", "r00_baseline"),
    ("sampling_", "r01_decoding"),
    # Round 1: the first RTN ladder, named before the m<>l<>a<>e<> scheme existed.
    ("quant_gate_w16", "r02_rtn_ladder"),
    ("quant_gate_mlp", "r02_rtn_ladder"),
    ("quant_gate_all3", "r02_rtn_ladder"),
    ("quant_gate_all4", "r02_rtn_ladder"),
    # Round 2: hold full_attn at 8 and vary one component at a time.
    ("quant_gate_m4l16a16e4", "r03_frontier"),
    ("quant_gate_m4l8a16e4", "r03_frontier"),
    ("quant_gate_m4l8a8e4", "r03_frontier"),
    ("quant_gate_m4l8a8e8", "r03_frontier"),
    ("quant_gate_m3l8a8e4", "r03_frontier"),
    ("quant_gate_m4l4a8e4", "r03_frontier"),
    ("quant_gate_m4l6a8e4", "r03_frontier"),
    # Round 3: retune the penalty; reject group size 64.
    ("quant_gate_m4l8a16e4_g64", "r04_penalty"),
    ("quant_gate_m4l8a8e4_g64", "r04_penalty"),
    ("quant_gate_m4l8a8e8_g64", "r04_penalty"),
    ("quant_gate_m4l6a8e4_g64", "r04_penalty"),
    ("quant_gate_m4l8a8e4_rp12", "r04_penalty"),
    # Round 4: push GDN down, buy embed back. All at rp=1.20.
    ("quant_gate_m4l6a8e8_rp12", "r05_gdn_depth"),
    ("quant_gate_m4l6a8e4_rp12", "r05_gdn_depth"),
    ("quant_gate_m4l5a8e4_rp12", "r05_gdn_depth"),
    ("quant_gate_m4l4a8e4_rp12", "r05_gdn_depth"),
    # Round 5: spend bucket C's headroom; reach bf16 exactly.
    ("quant_gate_m5l6a8e8_rp12", "r06_bucketC"),
    ("quant_gate_m5l6a8e4_rp12", "r06_bucketC"),
    ("quant_gate_m4l8a8e8_rp12", "r06_bucketC"),
]


def round_for(name: str) -> str:
    best = ""
    target = "r99_unsorted"
    for prefix, round_name in ROUND_MAP:
        if name.startswith(prefix) and len(prefix) > len(best):
            best, target = prefix, round_name
    return target


def move(source: Path, destination: Path, apply: bool) -> None:
    if not apply:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Prefer `git mv` so history follows the directory; fall back for untracked
    # runs (generations.jsonl is gitignored, so many of these are partly local).
    result = subprocess.run(
        ["git", "mv", str(source), str(destination)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        shutil.move(str(source), str(destination))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Actually move things")
    args = parser.parse_args()

    if not EXPERIMENTS.exists():
        raise SystemExit(f"no {EXPERIMENTS}/ here — run from the repo root")

    planned: dict[str, list[str]] = {}
    loose_files: list[Path] = []

    for entry in sorted(EXPERIMENTS.iterdir()):
        if entry.name in LEAVE_ALONE or entry.name.startswith("."):
            continue
        if entry.is_file():
            loose_files.append(entry)
            continue
        planned.setdefault(round_for(entry.name), []).append(entry.name)

    if not planned and not loose_files:
        print("already organized — nothing to move")
        return

    for round_name in sorted(planned):
        names = planned[round_name]
        print(f"\n{round_name}/   ({len(names)} runs)")
        for name in sorted(names):
            print(f"    {name}")
            move(EXPERIMENTS / name, ROUNDS / round_name / name, args.apply)

    if loose_files:
        print(f"\nr01_decoding/   ({len(loose_files)} loose files)")
        for path in loose_files:
            print(f"    {path.name}")
            move(path, ROUNDS / "r01_decoding" / path.name, args.apply)

    unsorted = planned.get("r99_unsorted", [])
    if unsorted:
        print(
            f"\nNOTE: {len(unsorted)} runs did not match any known prefix and went to "
            "r99_unsorted/.\n      Add them to ROUND_MAP in this script if they matter."
        )

    if args.apply:
        print("\ndone. `python scripts/results.py` still works — the ledger did not move.")
    else:
        print("\n(dry run — nothing moved. Re-run with --apply)")


if __name__ == "__main__":
    main()
