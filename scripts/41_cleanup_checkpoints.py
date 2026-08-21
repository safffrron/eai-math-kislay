#!/usr/bin/env python3
"""Historical dry-run-first cleanup after Week-1 packing.

For the current post-Week-2 retained state, use
``scripts/72_cleanup_week2_workspace.py``.  This older command remains only so
the Week-1 workflow is reproducible.

The script never deletes by glob. It has an explicit allow-list, verifies that
the final physical artifact exists, and defaults to a size report. Pass
``--apply`` only after reviewing every printed target. Once the submission is
confirmed, ``--post-submission`` also offers two reproducible expanded models.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


SAFE_TO_REMOVE = (
    "r08_gptq_m3l3a8e8",
    "r10_b1_pf30000.pt",
    "r10_b1_pf30000.pt.json",
    "r10_b1_pf30000.pt.keep_ids.json",
    "r10_b2_pf36000.pt",
    "r10_b2_pf36000.pt.json",
    "r10_b2_pf36000.pt.keep_ids.json",
    "r12_short2500_b_v30000.pt",
    "r12_short2500_b_v30000.pt.json",
    "r12_short2500_b_v30000.pt.keep_ids.json",
    "r13_sensitivity_original.pt",
    "r13_sensitivity_original.pt.json",
    "r13_sensitivity_short2500.pt",
    "r13_sensitivity_short2500.pt.json",
    "r13_short_b_m3l3a8e8_i100e3_token_zlib.ptz",
    "r13_short_b_m3l3a8e8_i100e3_token_zlib.ptz.json",
    "r13_short_b_m3l3a8e8_i100e3_token_zlib.ptz.keep_ids.json",
    "r13_short_c_activation",
    "r14_short_c_block16_activation",
    "r14_short_gptq_m3l4a8e8",
    "r14_short_gptq_m3l4a9e8",
    "r14_short_gptq_m3l4a10e8",
    "r14_short_gptq_m3l4a11e8",
    "r14_short_source_m16l16a8e8",
    "r14_short_source_m16l16a9e8",
    "r14_short_source_m16l16a10e8",
    "r14_short_source_m16l16a11e8",
)

KEEP_FOR_REPRODUCTION_AND_ROUND15 = (
    "week01_track1_40_block64.pt",
    "week01_track1_40_block64.pt.json",
    "r14_qwen3.5_short2500",
    "r14_short_c_block64_activation",
    "r14_short_sensitivity.pt",
    "r14_short_sensitivity.pt.json",
    "r13_short_b_m3l4a8e8_body_token_zlib.ptz",
    "r13_short_b_m3l4a8e8_body_token_zlib.ptz.json",
    "r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json",
)

POST_SUBMISSION_REMOVE = (
    # Both are ordinary expanded HF models that can be reconstructed from the
    # retained compact artifacts/recipes. They are never selected by default.
    "week01_track1_40_block64_restored",
    "r12_short2500_c_m5l6a8e4",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--post-submission",
        action="store_true",
        help="also target explicit reproducible expanded models after form submission",
    )
    return parser.parse_args()


def bytes_used(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        return path.lstat().st_size
    return sum(row.lstat().st_size for row in path.rglob("*") if row.is_file())


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    if root.name != "checkpoints" or not root.is_dir():
        raise SystemExit(f"refusing unexpected checkpoint root: {root}")
    required = (root / "week01_track1_40_block64.pt",)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit("final compressed artifact missing; cleanup is locked:\n  " + "\n  ".join(missing))

    print("KEEP FOR SUBMISSION REPRODUCTION AND ROUND 15")
    for name in KEEP_FOR_REPRODUCTION_AND_ROUND15:
        path = root / name
        if path.exists():
            print(f"  KEEP   {bytes_used(path) / 1e9:8.3f} GB  {name}")

    allowed = list(SAFE_TO_REMOVE)
    if args.post_submission:
        allowed.extend(POST_SUBMISSION_REMOVE)
    targets = [root / name for name in allowed if (root / name).exists()]
    total = sum(bytes_used(path) for path in targets)
    print("\nEXPLICIT REPRODUCIBLE CLEANUP TARGETS")
    for path in targets:
        print(f"  {'DELETE' if args.apply else 'WOULD DELETE':<12} "
              f"{bytes_used(path) / 1e9:8.3f} GB  {path.name}")
    print(f"\nrecoverable: {total / 1e9:.3f} GB across {len(targets)} paths")
    if not args.apply:
        suffix = " --post-submission" if args.post_submission else ""
        print(f"dry run only; rerun with{suffix} --apply after reviewing this exact list")
        return

    for path in targets:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    print(f"removed {len(targets)} explicit paths; recovered approximately {total / 1e9:.3f} GB")


if __name__ == "__main__":
    main()
