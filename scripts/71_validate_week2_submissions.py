#!/usr/bin/env python3
"""Build and statically validate the four Week-2 submission packages."""

from __future__ import annotations

import argparse
import json
import py_compile
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--github-root", type=Path)
    return parser.parse_args()


def validate(root: Path) -> None:
    for track in (1, 2):
        for target in (20, 40):
            submission = root / "25M2111" / "Week02" / f"Track{track}_{target}" / "Submission01"
            required = [
                "README.md", "code.py", "convert_from_hf_checkpoint.py",
                "dequantize_to_bf16.py", "pyproject.toml", "configs/compression.json",
                "results/week02-results.json", "results/artifact-manifest.json",
                "evaluation/run_public_eval.sh", "inference/smoke.py",
            ]
            missing = [name for name in required if not (submission / name).is_file()]
            if missing:
                raise SystemExit(f"{submission}: missing {missing}")
            if track == 2 and not (submission / "CUDA_ACCELERATION.md").is_file():
                raise SystemExit(f"{submission}: missing CUDA rationale")
            for path in submission.rglob("*.py"):
                py_compile.compile(str(path), doraise=True)
            tomllib.loads((submission / "pyproject.toml").read_text())
            json.loads((submission / "configs/compression.json").read_text())
            json.loads((submission / "results/artifact-manifest.json").read_text())
            completed = subprocess.run(
                [
                    "python", "-c",
                    "from code import convert_from_hf_checkpoint, convert_to_hf_checkpoint; "
                    "assert callable(convert_from_hf_checkpoint); assert callable(convert_to_hf_checkpoint); "
                    "print('conversion API: PASS')",
                ],
                cwd=submission,
                check=True,
                capture_output=True,
                text=True,
            )
            print(f"PASS {submission}: {completed.stdout.strip()}")


def main() -> None:
    args = parse_args()
    if args.github_root:
        validate(args.github_root)
        return
    with tempfile.TemporaryDirectory(prefix="week02-submission-test-") as directory:
        root = Path(directory) / "CS6013"
        root.mkdir()
        subprocess.run(
            ["python", "scripts/69_prepare_week2_submissions.py", "--github-root", str(root)],
            check=True,
        )
        validate(root)
        shutil.rmtree(root)


if __name__ == "__main__":
    main()
