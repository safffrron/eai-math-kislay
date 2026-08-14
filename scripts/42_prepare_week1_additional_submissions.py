#!/usr/bin/env python3
"""Materialize Week01 Track1_20, Track2_20, and Track2_40 submissions."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--github-root", type=Path, required=True)
    parser.add_argument("--enrollment", default="25M2111")
    return parser.parse_args()


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_tree(source: Path, destination: Path) -> None:
    if destination.exists():
        raise SystemExit(f"refusing to overwrite existing submission: {destination}")
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def copy_runtime(target: Path, *, b20: bool) -> None:
    shutil.copytree(
        "src/eaimath",
        target / "src/eaimath",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    common = ["02_baseline_eval.py", "03_merge_shards.py", "run_sharded.sh"]
    extra = (
        [
            "07_make_checkpoint.py",
            "09_brevity_sft.py",
            "10_build_gptq.py",
            "14_pack_submission.py",
            "15_restore_submission.py",
            "17_validate_artifact.py",
        ]
        if b20
        else [
            "09_brevity_sft.py",
            "30_capture_sensitivity.py",
            "33_build_block_adaptive_c.py",
            "36_pack_block_adaptive_c.py",
            "37_restore_block_adaptive_c.py",
            "38_validate_block_adaptive_c.py",
        ]
    )
    for name in common + extra:
        copy_file(Path("scripts") / name, target / "scripts" / name)


def rewrite_track(target: Path, track: int) -> None:
    replacements = (
        ("Track-1", f"Track-{track}"),
        ("Track 1", f"Track {track}"),
        ("Track1", f"Track{track}"),
        ("track1", f"track{track}"),
        ('"track": 1', f'"track": {track}'),
    )
    for path in target.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".md", ".json", ".toml", ".sh"}:
            continue
        text = path.read_text()
        for before, after in replacements:
            text = text.replace(before, after)
        path.write_text(text)


def add_cuda_document(target: Path, source: Path) -> None:
    copy_file(source, target / "CUDA_ACCELERATION.md")
    readme = target / "README.md"
    text = readme.read_text()
    marker = "\n## CUDA acceleration\n\n"
    if marker not in text:
        text += (
            marker
            + "This Track 2 submission uses the identical compressed artifact as the "
            "corresponding Track 1 model. See `CUDA_ACCELERATION.md` for the direct "
            "packed-kernel execution path and the boundary of the claim.\n"
        )
        readme.write_text(text)


def update_root_readme(root: Path, enrollment: str) -> None:
    readme = root / "README.md"
    header = (
        f"# CS6013 submissions — {enrollment}\n\n"
        "Week 01 evaluation and reproduction packages. Compressed artifacts "
        "are stored in the linked public Hugging Face repositories.\n"
    )
    links = [
        ("Week 01 / Track 1 / 20%", f"{enrollment}/Week01/Track1_20/Submission01"),
        ("Week 01 / Track 1 / 40%", f"{enrollment}/Week01/Track1_40/Submission01"),
        ("Week 01 / Track 2 / 20%", f"{enrollment}/Week01/Track2_20/Submission01"),
        ("Week 01 / Track 2 / 40%", f"{enrollment}/Week01/Track2_40/Submission01"),
    ]
    body = "\n".join(f"- [{label}]({path})" for label, path in links) + "\n"
    evaluator = (
        "\n## Evaluator starting point\n\n"
        "Open the required `Submission01` directory and follow its **Evaluate "
        "the submitted artifact** section. Evaluation requires installation, "
        "artifact download and hash verification, BF16 restoration, and then "
        "the smoke/evaluation commands. Retraining and recompression are "
        "documented separately and are not required to evaluate the uploaded "
        "checkpoint.\n\n"
        "The starter evaluator's `sparsity` argument is accepted for interface "
        "compatibility but is not used by either submitted method.\n"
    )
    readme.write_text(header + "\n" + body + evaluator)


def main() -> None:
    args = parse_args()
    week = args.github_root / args.enrollment / "Week01"
    track1_20 = week / "Track1_20" / "Submission01"
    track1_40 = week / "Track1_40" / "Submission01"
    track2_20 = week / "Track2_20" / "Submission01"
    track2_40 = week / "Track2_40" / "Submission01"
    if not track1_40.is_dir():
        raise SystemExit(f"existing Track1_40 submission not found: {track1_40}")

    copy_tree(Path("submissions/week01_track1_20"), track1_20)
    copy_runtime(track1_20, b20=True)

    copy_tree(track1_20, track2_20)
    rewrite_track(track2_20, 2)
    add_cuda_document(track2_20, Path("submissions/track2/CUDA_ACCELERATION_20.md"))

    copy_tree(track1_40, track2_40)
    rewrite_track(track2_40, 2)
    add_cuda_document(track2_40, Path("submissions/track2/CUDA_ACCELERATION_40.md"))

    update_root_readme(args.github_root, args.enrollment)
    print(track1_20)
    print(track2_20)
    print(track2_40)


if __name__ == "__main__":
    main()
