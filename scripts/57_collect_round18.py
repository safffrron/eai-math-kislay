#!/usr/bin/env python3
"""Print rich, paste-ready checkpoint evidence for Round 18."""

from __future__ import annotations

import json
import math
import re
from itertools import combinations
from pathlib import Path

from eaimath.workspace import round_log_files

ROUND = "r18_checkpoint_refinement"
ROOT = Path("experiments/rounds") / ROUND
R16 = Path("experiments/rounds/r16_physical_causal")
R13 = Path("experiments/rounds/r13_discrete_allocation")
CANDIDATES = (
    ("c_nested_act", "C"),
    ("c_nested_weight", "C"),
    ("c_nested_fisher", "C"),
    ("c_nested_tail", "C"),
    ("b_postq_hard_r8", "B"),
    ("b_postq_kl_r8", "B"),
    ("b_postq_mixed_r8", "B"),
    ("b_postq_jsd_r8", "B"),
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


def prediction_map(root: Path, tag: str) -> dict[str, bool] | None:
    path = root / f"{tag}_checkpoint_t32768_rp120" / "generations.jsonl"
    if not path.is_file():
        return None
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rows[str(row["example_id"])] = bool(row["correct"])
    return rows


def exact_two_sided_binomial(left_only: int, right_only: int) -> float:
    n = left_only + right_only
    if n == 0:
        return 1.0
    low = min(left_only, right_only)
    probability = 2.0 * sum(math.comb(n, k) for k in range(low + 1)) / 2**n
    return min(1.0, probability)


def paired(root: Path, baseline_tag: str, candidate_tag: str) -> dict | None:
    baseline = prediction_map(root, baseline_tag)
    candidate = prediction_map(ROOT, candidate_tag)
    if baseline is None or candidate is None or set(baseline) != set(candidate):
        return None
    baseline_only = sum(baseline[key] and not candidate[key] for key in baseline)
    candidate_only = sum(candidate[key] and not baseline[key] for key in baseline)
    return {
        "baseline_only": baseline_only,
        "candidate_only": candidate_only,
        "discordant": baseline_only + candidate_only,
        "p": exact_two_sided_binomial(baseline_only, candidate_only),
    }


def upgraded_set(report: dict) -> set[str]:
    base_path = report.get("base_allocation")
    if not base_path:
        return set()
    base = load(Path(base_path)) or load(ROOT / "live-c-base-allocation.json") or {}
    before = base.get("selected_bits", {})
    after = report.get("selected_bits", {})
    return {
        f"{name}#{index}"
        for name, widths in after.items()
        for index, bits in enumerate(widths)
        if name in before and index < len(before[name]) and bits > before[name][index]
    }


def compact_components(report: dict) -> str:
    histogram = report.get("block_histogram", {})
    pieces = []
    for component in ("mlp", "linear_attn", "full_attn"):
        counts = histogram.get(component, {})
        if counts:
            pieces.append(component + "=" + "/".join(f"{bits}b:{count}" for bits, count in counts.items()))
    return "; ".join(pieces)


def main() -> None:
    print("ROUND 18 EVIDENCE")
    print(
        "design: 4 monotonic C enhancement arms + 4 physically charged "
        "post-quantization B distillation arms"
    )
    teacher = load(ROOT / "live-teacher-cache.json") or {}
    tail = load(ROOT / "live-tail-fisher.json") or {}
    if teacher:
        print(
            f"teacher cache: {teacher.get('records')} traces / "
            f"{teacher.get('supervised_positions', 0):,} positions / "
            f"vocab {teacher.get('retained_vocab', 0):,} / top-{teacher.get('top_k')} / "
            f"top mass {teacher.get('mean_topk_probability_mass', 0):.6f} / "
            f"other {teacher.get('mean_other_probability_mass', 0):.6f} / "
            f"{teacher.get('cache_bytes', 0):,} cache bytes"
        )
    if tail:
        print(
            f"tail Fisher: {tail.get('num_samples')} traces / {tail.get('tokens', 0):,} "
            f"tokens / {tail.get('supervised_tokens', 0):,} supervised / "
            f"{tail.get('linear_modules')} linears / mean loss "
            f"{tail.get('mean_completion_loss', 0):.6f}"
        )

    print("\nFINAL FUNNEL")
    header = (
        f"{'candidate':<26}{'band':>6}{'tier':>8}{'n':>6}{'acc':>8}{'parse':>8}"
        f"{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}{'bytes':>15}"
    )
    print(header)
    print("-" * len(header))
    for tag, band in CANDIDATES:
        result = deepest(tag)
        physical = (
            load(ROOT / f"live-{tag}-artifact.json")
            if band == "C"
            else load(ROOT / f"live-{tag}-package.json")
        ) or {}
        size = int(physical.get("disk_bytes" if band == "C" else "total_bytes", 0))
        if result is None:
            print(f"{tag:<26}{band:>6}{'MISSING':>40}{size:>15,}")
            continue
        tier, metrics, _sources = result
        finished = metrics.get("accuracy_when_finished")
        fin = "—" if finished is None else f"{finished:.3f}"
        print(
            f"{tag:<26}{band:>6}{tier:>8}{metrics['num_examples']:>6}"
            f"{metrics['accuracy']:>8.3f}{metrics['parse_rate']:>8.3f}"
            f"{metrics['truncation_rate']:>8.3f}"
            f"{metrics['mean_generated_tokens']:>11.0f}{fin:>10}{size:>15,}"
        )

    print("\nC MECHANISM EVIDENCE (all transitions are from frozen R16)")
    allocation_reports = {}
    for tag, band in CANDIDATES:
        if band != "C":
            continue
        report = load(ROOT / f"live-{tag}-allocation.json") or {}
        allocation_reports[tag] = report
        transitions = report.get("transition_histogram") or {}
        changed = ", ".join(
            f"{key}:{value}" for key, value in transitions.items() if key.split("->")[0] != key.split("->")[1]
        )
        print(
            f"{tag}: objective={report.get('objective')}; base={report.get('base_total_bytes', 0):,}; "
            f"added={report.get('added_bytes', 0):,}; upgrades={report.get('upgrade_blocks', 0):,} "
            f"blocks/{report.get('upgraded_weights', 0):,} weights; "
            f"downgrades={report.get('downgrade_blocks')}; proxy gain="
            f"{report.get('distortion_reduction', 0):.6g}; transitions [{changed}]"
        )
        print(f"  final component widths: {compact_components(report)}")
    print("C upgrade-set overlap:")
    for left, right in combinations(allocation_reports, 2):
        a, b = upgraded_set(allocation_reports[left]), upgraded_set(allocation_reports[right])
        union = a | b
        jaccard = len(a & b) / len(union) if union else 1.0
        print(f"  {left} vs {right}: shared={len(a & b):,}; union={len(union):,}; J={jaccard:.4f}")

    print("\nB TRAINING AND PHYSICAL EVIDENCE")
    for tag, band in CANDIDATES:
        if band != "B":
            continue
        training = load(ROOT / f"live-{tag}-training.json") or {}
        package = load(ROOT / f"live-{tag}-package.json") or {}
        curve = training.get("metrics", [])
        if curve:
            first, final = curve[0], curve[-1]
            best = min(curve, key=lambda row: row["total"])
            maximum_grad = max(row["gradient_norm"] for row in curve)
            curve_text = (
                f"loss {first['total']:.6f}->{final['total']:.6f} "
                f"(best {best['total']:.6f}@{best['step']}); hard "
                f"{first['hard']:.5f}->{final['hard']:.5f}; KL "
                f"{first['kl']:.5f}->{final['kl']:.5f}; max grad {maximum_grad:.4f}"
            )
        else:
            curve_text = "training curve missing"
        print(
            f"{tag}: objective={training.get('objective')}; steps={training.get('optimizer_steps')}; "
            f"trainable={training.get('trainable_parameters', 0):,}; adapter disk="
            f"{package.get('adapter_disk_bytes', 0):,}; physical total="
            f"{package.get('total_bytes', 0):,}; margin={package.get('margin_bytes', 0):,}; "
            f"{curve_text}"
        )

    print("\nPAIRED FLIPS AGAINST INCUMBENT FRONTIERS")
    for tag, band in CANDIDATES:
        result = paired(
            R16 if band == "C" else R13,
            "c_physical_raw_seed1501" if band == "C" else "short_b_m3l4a8e8_body_token_zlib",
            tag,
        )
        if result:
            print(
                f"{tag}: incumbent-only={result['baseline_only']}; "
                f"new-only={result['candidate_only']}; discordant={result['discordant']}; "
                f"exact p={result['p']:.6f}"
            )
        else:
            print(f"{tag}: paired checkpoint generations unavailable")

    print("\nPER-DATASET CHECKPOINT METRICS")
    for tag, _band in CANDIDATES:
        result = deepest(tag)
        if not result or result[0] != "n=560":
            continue
        sources = result[2]
        values = "; ".join(
            f"{source} n={row['num_examples']} acc={row['accuracy']:.3f} "
            f"trunc={row['truncation_rate']:.3f}"
            for source, row in sorted(sources.items())
        )
        print(f"{tag}: {values}")

    print("\nSTAGE TIMINGS")
    state = load(Path(".work/r18/progress.json"))
    if state:
        completed = [
            (task.get("finished_at", 0) - task.get("started_at", task.get("finished_at", 0)), task)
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
