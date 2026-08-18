#!/usr/bin/env python3
"""Print paste-ready outcome and mechanism evidence for Round 19."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from eaimath.workspace import round_log_files

ROUND = "r19_replication_distillation"
ROOT = Path("experiments/rounds") / ROUND
R18 = Path("experiments/rounds/r18_checkpoint_refinement")
CANDIDATES = (
    ("c_tail_rep", "C"),
    ("c_tail_consensus", "C"),
    ("c_eos", "C"),
    ("c_tail_plus", "C"),
    ("b_jsd_r8_best", "B"),
    ("b_jsd_r14_best", "B"),
    ("b_jsd_r14_k100t1", "B"),
    ("b_jsd_r14_tail", "B"),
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


def paired(tag: str, band: str) -> dict | None:
    baseline = predictions(R18, "c_nested_tail" if band == "C" else "b_postq_jsd_r8")
    candidate = predictions(ROOT, tag)
    if baseline is None or candidate is None or set(baseline) != set(candidate):
        return None
    old = sum(baseline[key] and not candidate[key] for key in baseline)
    new = sum(candidate[key] and not baseline[key] for key in baseline)
    return {"old": old, "new": new, "discordant": old + new, "p": exact_binomial(old, new)}


def selected_blocks(report: dict) -> dict[str, int]:
    return {
        f"{name}#{index}": int(bits)
        for name, widths in report.get("selected_bits", {}).items()
        for index, bits in enumerate(widths)
    }


def main() -> None:
    print("ROUND 19 EVIDENCE")
    print("design: 4 C replication/termination arms + 4 best-step/rank/cache/position B arms")
    for name in ("tail-rep-fisher", "eos-fisher", "tail-consensus", "teacher_k64t2", "teacher_k100t1"):
        report = load(ROOT / f"live-{name}.json") or {}
        if report:
            print(
                f"{name}: samples={report.get('num_samples', report.get('records'))}; "
                f"positions={report.get('supervised_tokens', report.get('supervised_positions'))}; "
                f"top_k={report.get('top_k')}; temperature={report.get('temperature')}; "
                f"mass={report.get('mean_topk_probability_mass')}; mode={report.get('blend_mode')}"
            )

    print("\nFINAL FUNNEL")
    header = (
        f"{'candidate':<25}{'band':>6}{'tier':>8}{'n':>6}{'acc':>8}{'parse':>8}"
        f"{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}{'bytes':>15}"
    )
    print(header)
    print("-" * len(header))
    for tag, band in CANDIDATES:
        result = deepest(tag)
        physical = load(ROOT / f"live-{tag}-{'artifact' if band == 'C' else 'package'}.json") or {}
        size = int(physical.get("disk_bytes" if band == "C" else "total_bytes", 0))
        if result is None:
            print(f"{tag:<25}{band:>6}{'MISSING':>40}{size:>15,}")
            continue
        tier, metrics, _sources = result
        finished = metrics.get("accuracy_when_finished")
        fin = "—" if finished is None else f"{finished:.3f}"
        print(
            f"{tag:<25}{band:>6}{tier:>8}{metrics['num_examples']:>6}"
            f"{metrics['accuracy']:>8.3f}{metrics['parse_rate']:>8.3f}"
            f"{metrics['truncation_rate']:>8.3f}{metrics['mean_generated_tokens']:>11.0f}"
            f"{fin:>10}{size:>15,}"
        )

    print("\nC REPLICATION AND FINAL-BYTE EVIDENCE")
    incumbent = load(Path("checkpoints/r18/allocations/c_nested_tail/block_adaptive_report.json")) or {}
    incumbent_blocks = selected_blocks(incumbent)
    for tag, band in CANDIDATES:
        if band != "C":
            continue
        report = load(ROOT / f"live-{tag}-allocation.json") or {}
        blocks = selected_blocks(report)
        same = sum(incumbent_blocks.get(key) == bits for key, bits in blocks.items())
        changed = sum(incumbent_blocks.get(key) != bits for key, bits in blocks.items())
        print(
            f"{tag}: base={report.get('base_total_bytes', 0):,}; added={report.get('added_bytes', 0):,}; "
            f"upgrades={report.get('upgrade_blocks', 0)} blocks/{report.get('upgraded_weights', 0):,} weights; "
            f"downgrades={report.get('downgrade_blocks')}; same/changed vs R18={same}/{changed}; "
            f"proxy_gain={report.get('distortion_reduction', 0):.6g}"
        )

    print("\nB BEST-CHECKPOINT AND PHYSICAL EVIDENCE")
    for tag, band in CANDIDATES:
        if band != "B":
            continue
        training = load(ROOT / f"live-{tag}-training.json") or {}
        package = load(ROOT / f"live-{tag}-package.json") or {}
        curve = training.get("metrics", [])
        final = curve[-1].get("total") if curve else None
        print(
            f"{tag}: rank={training.get('lora_rank')}; profile={training.get('position_profile')}; "
            f"top_k={training.get('top_k')}; T={training.get('temperature')}; "
            f"steps={training.get('optimizer_steps')}; selected={training.get('selected_step')}; "
            f"selected_loss={training.get('selected_training_objective')}; final_loss={final}; "
            f"adapter={package.get('adapter_disk_bytes', 0):,}; total={package.get('total_bytes', 0):,}; "
            f"margin={package.get('margin_bytes', 0):,}"
        )

    print("\nPAIRED FLIPS AGAINST ROUND 18 PROVISIONAL FRONTIERS")
    for tag, band in CANDIDATES:
        result = paired(tag, band)
        if result:
            print(
                f"{tag}: R18-only={result['old']}; new-only={result['new']}; "
                f"discordant={result['discordant']}; exact p={result['p']:.6f}"
            )
        else:
            print(f"{tag}: paired checkpoint generations unavailable")

    print("\nPER-DATASET CHECKPOINT METRICS")
    for tag, _band in CANDIDATES:
        result = deepest(tag)
        if not result or result[0] != "n=560":
            continue
        values = "; ".join(
            f"{source} n={row['num_examples']} acc={row['accuracy']:.3f} trunc={row['truncation_rate']:.3f}"
            for source, row in sorted(result[2].items())
        )
        print(f"{tag}: {values}")

    print("\nSTAGE TIMINGS")
    state = load(Path(".work/r19/progress.json"))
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
