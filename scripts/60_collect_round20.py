#!/usr/bin/env python3
"""Print paste-ready outcome, held-out, factorial and structural evidence for R20."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eaimath.workspace import round_log_files

ROUND = "r20_heldout_structural"
ROOT = Path("experiments/rounds") / ROUND
R18 = Path("experiments/rounds/r18_checkpoint_refinement")
CANDIDATES = (
    "b_r8_k64_uniform",
    "b_r8_k64_tailboost",
    "b_r8_k100_uniform",
    "b_r8_k100_tailboost",
    "b_r16_mlp_tailboost",
    "b_r16_attn_tailboost",
)
TIERS = (("signal_n30", "n=30"), ("gate", "n=100"), ("checkpoint", "n=560"))
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|ABORT|FAILED", re.I)


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def deepest(tag: str) -> tuple[str, dict, dict] | None:
    for suffix, label in reversed(TIERS):
        payload = load(ROOT / f"{tag}_{suffix}_t32768_rp120" / "summary.json")
        if payload:
            return label, payload["overall"], payload.get("by_source", {})
    return None


def predictions(root: Path, tag: str) -> dict[str, bool] | None:
    path = root / f"{tag}_checkpoint_t32768_rp120" / "generations.jsonl"
    if not path.is_file():
        return None
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rows[str(row["example_id"])] = bool(row["correct"])
    return rows


def exact_binomial(left: int, right: int) -> float:
    n = left + right
    if not n:
        return 1.0
    low = min(left, right)
    return min(1.0, 2 * sum(math.comb(n, index) for index in range(low + 1)) / 2**n)


def paired(left_root: Path, left_tag: str, right_root: Path, right_tag: str) -> dict | None:
    left = predictions(left_root, left_tag)
    right = predictions(right_root, right_tag)
    if left is None or right is None or set(left) != set(right):
        return None
    left_only = sum(left[key] and not right[key] for key in left)
    right_only = sum(right[key] and not left[key] for key in left)
    return {
        "left_only": left_only,
        "right_only": right_only,
        "discordant": left_only + right_only,
        "p": exact_binomial(left_only, right_only),
    }


def validation_points(report: dict) -> list[dict]:
    return [row for row in report.get("metrics", []) if "validation_total" in row]


def main() -> None:
    print("ROUND 20 EVIDENCE")
    print("design: 4-arm rank8 cache/position factorial + 2 structural rank16 allocation arms")
    for name in ("teacher_k64t2", "teacher_k100t1"):
        report = load(ROOT / f"live-{name}.json") or {}
        print(
            f"{name}: records={report.get('records')}; positions={report.get('supervised_positions')}; "
            f"top_k={report.get('top_k')}; T={report.get('temperature')}; "
            f"retained_mass={report.get('mean_topk_probability_mass')}; "
            f"selection_sha256={report.get('selection_sha256')}"
        )

    print("\nFINAL FUNNEL")
    header = (
        f"{'candidate':<29}{'tier':>8}{'n':>6}{'acc':>8}{'parse':>8}{'trunc':>8}"
        f"{'mean tok':>11}{'acc|fin':>10}{'bytes':>15}"
    )
    print(header)
    print("-" * len(header))
    for tag in CANDIDATES:
        result = deepest(tag)
        package = load(ROOT / f"live-{tag}-package.json") or {}
        size = int(package.get("total_bytes", 0))
        if result is None:
            print(f"{tag:<29}{'MISSING':>40}{size:>15,}")
            continue
        tier, metrics, _sources = result
        finished = metrics.get("accuracy_when_finished")
        fin = "—" if finished is None else f"{finished:.3f}"
        print(
            f"{tag:<29}{tier:>8}{metrics['num_examples']:>6}{metrics['accuracy']:>8.3f}"
            f"{metrics['parse_rate']:>8.3f}{metrics['truncation_rate']:>8.3f}"
            f"{metrics['mean_generated_tokens']:>11.0f}{fin:>10}{size:>15,}"
        )

    print("\nHELD-OUT SELECTION AND CAPACITY EVIDENCE")
    for tag in CANDIDATES:
        training = load(ROOT / f"live-{tag}-training.json") or {}
        package = load(ROOT / f"live-{tag}-package.json") or {}
        points = validation_points(training)
        final_validation = points[-1]["validation_total"] if points else None
        best_training = min((row["total"] for row in training.get("metrics", [])), default=None)
        print(
            f"{tag}: train/val={training.get('training_records')}/{training.get('validation_records')}; "
            f"profile={training.get('position_profile')}; target={training.get('target_profile')}; "
            f"rank={training.get('lora_rank')}; params={training.get('trainable_parameters', 0):,}; "
            f"top_k={training.get('top_k')}; T={training.get('temperature')}; "
            f"selected_step={training.get('selected_step')}/{training.get('optimizer_steps')}; "
            f"selected_val={training.get('selected_objective')}; final_val={final_validation}; "
            f"best_train={best_training}; validations={len(points)}; "
            f"adapter={package.get('adapter_disk_bytes', 0):,}; margin={package.get('margin_bytes', 0):,}"
        )

    print("\nPAIRED FLIPS AGAINST ROUND 18 B FRONTIER")
    for tag in CANDIDATES:
        result = paired(R18, "b_postq_jsd_r8", ROOT, tag)
        if result:
            print(
                f"{tag}: R18-only={result['left_only']}; new-only={result['right_only']}; "
                f"discordant={result['discordant']}; exact p={result['p']:.6f}"
            )
        else:
            print(f"{tag}: paired checkpoint generations unavailable")

    print("\nFACTORIAL AND STRUCTURAL CONTRASTS")
    contrasts = (
        ("tailboost@k64", "b_r8_k64_uniform", "b_r8_k64_tailboost"),
        ("tailboost@k100", "b_r8_k100_uniform", "b_r8_k100_tailboost"),
        ("k100@uniform", "b_r8_k64_uniform", "b_r8_k100_uniform"),
        ("k100@tailboost", "b_r8_k64_tailboost", "b_r8_k100_tailboost"),
        ("MLP-only vs all", "b_r8_k100_tailboost", "b_r16_mlp_tailboost"),
        ("attention/GDN-only vs all", "b_r8_k100_tailboost", "b_r16_attn_tailboost"),
    )
    for label, left, right in contrasts:
        left_result, right_result = deepest(left), deepest(right)
        delta = None
        if left_result and right_result and left_result[0] == right_result[0] == "n=560":
            delta = right_result[1]["accuracy"] - left_result[1]["accuracy"]
        result = paired(ROOT, left, ROOT, right)
        if result:
            print(
                f"{label}: delta={delta:+.3f}; left-only={result['left_only']}; "
                f"right-only={result['right_only']}; p={result['p']:.6f}"
            )
        else:
            print(f"{label}: delta={delta}; paired generations unavailable")

    print("\nPER-DATASET CHECKPOINT METRICS")
    for tag in CANDIDATES:
        result = deepest(tag)
        if not result or result[0] != "n=560":
            continue
        values = "; ".join(
            f"{source} n={row['num_examples']} acc={row['accuracy']:.3f} trunc={row['truncation_rate']:.3f}"
            for source, row in sorted(result[2].items())
        )
        print(f"{tag}: {values}")

    print("\nSTAGE TIMINGS")
    state = load(Path(".work/r20/progress.json"))
    if state:
        completed = [
            (task["finished_at"] - task.get("started_at", task["finished_at"]), task)
            for task in state["tasks"]
            if task.get("status") == "done" and task.get("finished_at")
        ]
        done = sum(task["status"] in {"done", "skipped"} for task in state["tasks"])
        print(f"{done}/{len(state['tasks'])} stages complete")
        for seconds, task in sorted(completed, reverse=True)[:12]:
            print(f"  {task['key']}: {seconds / 60:.1f} min")
    else:
        print("progress state missing")

    print("\nDIAGNOSTICS")
    rows = []
    for log in round_log_files(ROUND):
        rows.extend(
            f"{log.name}:{number}: {line}"
            for number, line in enumerate(log.read_text(errors="replace").splitlines(), 1)
            if DIAGNOSTIC.search(line)
        )
    print("\n".join(rows[:200]) if rows else "none")


if __name__ == "__main__":
    main()
