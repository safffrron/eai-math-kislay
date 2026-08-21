#!/usr/bin/env python3
"""Materialize all four Week-2 GitHub submission directories."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ENROLLMENT = "25M2111"
GITHUB = "safffrron"
HF = "safffrron"
SELECTION_COMMIT = "4016f28765aff8bd7ce0d14222f83020476ce543"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--github-root", type=Path, required=True)
    return parser.parse_args()


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_runtime(target: Path, target_pct: int) -> None:
    shutil.copytree(
        "src/eaimath",
        target / "src/eaimath",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
    )
    common = ["02_baseline_eval.py", "03_merge_shards.py", "run_sharded.sh"]
    specific = (
        [
            "07_make_checkpoint.py", "09_brevity_sft.py", "10_build_gptq.py",
            "14_pack_submission.py", "15_restore_submission.py",
            "17_validate_artifact.py", "53_cache_teacher_topk.py",
            "54_distill_quantized_adapter.py", "55_validate_adapter_representation.py",
            "56_apply_adapter.py",
        ]
        if target_pct == 20
        else [
            "09_brevity_sft.py", "30_capture_sensitivity.py",
            "33_build_block_adaptive_c.py", "36_pack_block_adaptive_c.py",
            "37_restore_block_adaptive_c.py", "38_validate_block_adaptive_c.py",
        ]
    )
    for name in common + specific:
        copy_file(Path("scripts") / name, target / "scripts" / name)


def artifact_manifest(target_pct: int, track: int) -> dict:
    base = {
        "schema": "eaimath-submission-manifest-v2",
        "enrollment": ENROLLMENT,
        "week": 2,
        "track": track,
        "compression_target": target_pct,
        "github_url": (
            f"https://github.com/{GITHUB}/CS6013/tree/main/{ENROLLMENT}/"
            f"Week02/Track{track}_{target_pct}/Submission01"
        ),
        "hf_url": (
            f"https://huggingface.co/{HF}/{ENROLLMENT}-Week02-"
            f"Track{track}-{target_pct}-Submission01"
        ),
        "selection_commit": SELECTION_COMMIT,
        "artifact_location": "Hugging Face repository; model binaries are not stored in Git",
    }
    if target_pct == 20:
        base.update(
            {
                "candidate": "b_r18_jsd",
                "representation": "packed base plus retained IDs plus rank-8 adapter",
                "charged_bytes": 1_657_231_034,
                "ceiling_bytes": 1_682_400_000,
                "base_artifact": "week02_20_base.ptz",
                "base_sha256": "2b63ba3af765f54baf78536c0b46b4a8ccf9f6ac2b294001b7653e9069410091",
                "keep_ids": "week02_20_keep_ids.json",
                "keep_ids_sha256": "3b4ad01e01b0f72d05c92ae00c4457adc2a85b1d80749837b980039cf107a9a2",
                "adapter": "adapter/",
            }
        )
    else:
        base.update(
            {
                "candidate": "c_r18_tail",
                "representation": "tail-Fisher successive-refinement block64",
                "charged_bytes": 3_359_426_040,
                "ceiling_bytes": 3_360_000_000,
                "artifact": "week02_40_tail_fisher_block64.pt",
                "artifact_sha256": "fce48abc65e13f86308f6886417c640fb72ea6b48389818b75574221f5717dd0",
                "selection_note": "explicit post-holdout robustness override",
            }
        )
    return base


def rewrite_track(target: Path, track: int, target_pct: int) -> None:
    replacements = (
        ("Track 1", f"Track {track}"),
        ("Track1", f"Track{track}"),
        ("track1", f"track{track}"),
        (f'"track": 1', f'"track": {track}'),
    )
    for path in target.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".md", ".json", ".toml", ".sh"}:
            continue
        text = path.read_text()
        for before, after in replacements:
            text = text.replace(before, after)
        path.write_text(text)
    copy_file(
        Path(f"submissions/track2/CUDA_ACCELERATION_WEEK2_{target_pct}.md"),
        target / "CUDA_ACCELERATION.md",
    )
    with (target / "README.md").open("a") as handle:
        handle.write(
            "\n## Track 2 CUDA rationale\n\n"
            "This is byte-for-byte the corresponding Track 1 representation. "
            "`CUDA_ACCELERATION.md` explains how its physical operators map to "
            "packed CUDA execution and clearly separates that realizability "
            "argument from the submitted BF16-compatible evaluation path.\n"
        )


def update_root_readme(root: Path) -> None:
    rows = []
    for week in (1, 2):
        for track in (1, 2):
            for target in (20, 40):
                path = f"{ENROLLMENT}/Week{week:02d}/Track{track}_{target}/Submission01"
                repo = f"{ENROLLMENT}-Week{week:02d}-Track{track}-{target}-Submission01"
                rows.append(
                    f"| Week {week:02d} / Track {track} / {target}% | "
                    f"[code]({path}) | [checkpoint](https://huggingface.co/{HF}/{repo}) |"
                )
    root.joinpath("README.md").write_text(
        f"# CS6013 submissions — {ENROLLMENT}\n\n"
        "Evaluation and reproduction packages. Compressed checkpoints are in "
        "the linked public Hugging Face repositories. Open the required "
        "`Submission01` folder and follow **Evaluate the uploaded checkpoint**.\n\n"
        "| Submission | GitHub | Hugging Face |\n"
        "|---|---|---|\n"
        + "\n".join(rows)
        + "\n"
    )
    root.joinpath(".gitignore").write_text(
        "__pycache__/\n*.pyc\n*.pt\n*.ptz\n*.safetensors\n.venv/\n.env\n"
    )


def main() -> None:
    args = parse_args()
    week = args.github_root / ENROLLMENT / "Week02"
    for target_pct in (20, 40):
        source = Path(f"submissions/week02_track1_{target_pct}")
        track1 = week / f"Track1_{target_pct}" / "Submission01"
        if track1.exists():
            raise SystemExit(f"refusing to overwrite existing submission: {track1}")
        shutil.copytree(source, track1, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        copy_runtime(track1, target_pct)
        copy_file(
            Path("experiments/rounds/r23_week2_checkpoint/archived-summary.json"),
            track1 / "results" / "round23-matched-evidence.json",
        )
        (track1 / "results" / "artifact-manifest.json").write_text(
            json.dumps(artifact_manifest(target_pct, 1), indent=2) + "\n"
        )

        track2 = week / f"Track2_{target_pct}" / "Submission01"
        shutil.copytree(track1, track2)
        rewrite_track(track2, 2, target_pct)
        (track2 / "results" / "artifact-manifest.json").write_text(
            json.dumps(artifact_manifest(target_pct, 2), indent=2) + "\n"
        )

    update_root_readme(args.github_root)
    for path in sorted(week.glob("Track*/Submission01")):
        print(path)


if __name__ == "__main__":
    main()
