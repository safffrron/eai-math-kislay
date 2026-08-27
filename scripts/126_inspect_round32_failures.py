#!/usr/bin/env python3
"""Inspect Round-32 paired failures and emit bounded response excerpts.

Raw generations are intentionally gitignored, so this script must run on the
machine that executed Round 32. It separates termination, parsing, finished
wrong answers, run-to-run instability, and paired candidate/control flips.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


ROUND = Path("experiments/rounds/r32_reliability_opd")
CHECKPOINT_RUNS = {
    "r13_a": "b_r13_n560_a", "r13_b": "b_r13_n560_b",
    "r31_a": "b_r31_identity_n560_a", "r31_b": "b_r31_identity_n560_b",
    "rep_a": "b_rep_identity_384_n560_a", "rep_b": "b_rep_identity_384_n560_b",
    "scale_a": "b_scale_identity_685_n560_a", "scale_b": "b_scale_identity_685_n560_b",
}
TERM_RUNS = {
    "r13": "b_r13_term65", "r31": "b_r31_identity_term65",
    "rep": "b_rep_identity_384_term65",
}
# Keep operators separate from adjacent numbers.  The first version treated a
# tail such as ``+10+10+10...`` as one enormous token and therefore assigned it
# zero repetition even though it is an obvious decoding attractor.
WORD = re.compile(r"[A-Za-z_]+|\d+(?:\.\d+)?|[+*/=.-]")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, default=ROUND)
    parser.add_argument("--checkpoint-examples", type=Path, default=Path("data/r27_reset/checkpoint.jsonl"))
    parser.add_argument("--termination-examples", type=Path, default=Path("data/r27_reset/termination_dev.jsonl"))
    parser.add_argument("--out-json", type=Path, default=ROUND / "failure-analysis.json")
    parser.add_argument("--out-md", type=Path, default=ROUND / "failure-analysis.md")
    parser.add_argument("--max-examples", type=int, default=4)
    parser.add_argument("--excerpt-chars", type=int, default=700)
    parser.add_argument("--print-markdown", action="store_true")
    return parser.parse_args()


def load_rows(path: Path) -> dict[str, dict]:
    if not path.is_file():
        raise SystemExit(f"missing raw generations: {path}")
    rows = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            key = str(row["example_id"])
            if key in rows:
                raise SystemExit(f"duplicate example id in {path}: {key}")
            rows[key] = row
    return rows


def load_examples(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    rows = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            key = str(row.get("example_id") or row.get("id") or "")
            if key:
                rows[key] = row
    return rows


def category(row: dict) -> str:
    if bool(row.get("correct")):
        return "correct"
    parsed = row.get("predicted") is not None
    if not bool(row.get("finished")):
        return "truncated_parsed_wrong" if parsed else "truncated_unparsed"
    return "finished_wrong" if parsed else "finished_unparsed"


def tail_repeat_ratio(response: str, width: int = 6) -> float:
    words = WORD.findall(response[-12000:].casefold())
    if len(words) < width * 2:
        return 0.0
    grams = [tuple(words[i:i + width]) for i in range(len(words) - width + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def summarize(rows: dict[str, dict]) -> dict:
    categories = Counter(category(row) for row in rows.values())
    failures = [row for row in rows.values() if not row.get("correct")]
    repeat = [tail_repeat_ratio(str(row.get("response") or "")) for row in failures]
    return {
        "n": len(rows),
        "correct": categories["correct"],
        "categories": dict(categories),
        "high_tail_repetition_failures": sum(value >= 0.35 for value in repeat),
        "mean_tail_repeat_ratio_failures": sum(repeat) / max(len(repeat), 1),
    }


def instability(left: dict[str, dict], right: dict[str, dict]) -> dict:
    shared = sorted(set(left) & set(right))
    return {
        "shared": len(shared),
        "correctness_flips": sum(bool(left[k]["correct"]) != bool(right[k]["correct"]) for k in shared),
        "left_only": sum(bool(left[k]["correct"]) and not right[k]["correct"] for k in shared),
        "right_only": sum(not left[k]["correct"] and bool(right[k]["correct"]) for k in shared),
        "response_changed": sum(left[k].get("response") != right[k].get("response") for k in shared),
        "mean_absolute_token_delta": (
            sum(abs(int(left[k]["num_generated_tokens"]) - int(right[k]["num_generated_tokens"])) for k in shared)
            / max(len(shared), 1)
        ),
    }


def paired(left: dict[str, dict], right: dict[str, dict]) -> dict:
    shared = sorted(set(left) & set(right))
    return {
        "shared": len(shared),
        "left_only_ids": [k for k in shared if left[k]["correct"] and not right[k]["correct"]],
        "right_only_ids": [k for k in shared if not left[k]["correct"] and right[k]["correct"]],
        "both_wrong_ids": [k for k in shared if not left[k]["correct"] and not right[k]["correct"]],
    }


def excerpt(row: dict, chars: int) -> dict:
    response = str(row.get("response") or "")
    return {
        "category": category(row), "gold": row.get("gold"), "predicted": row.get("predicted"),
        "tokens": row.get("num_generated_tokens"), "finished": row.get("finished"),
        "think_closed": row.get("think_closed"), "tail_repeat_ratio": round(tail_repeat_ratio(response), 4),
        "head": response[: chars // 2].replace("\n", " "),
        "tail": response[-chars:].replace("\n", " "),
    }


def example_record(example_id: str, examples: dict[str, dict], runs: dict[str, dict], chars: int) -> dict:
    source = examples.get(example_id, {})
    return {
        "example_id": example_id,
        "problem": source.get("problem"),
        "answer": source.get("answer"),
        "runs": {name: excerpt(rows[example_id], chars) for name, rows in runs.items() if example_id in rows},
    }


def representative_failures(ids: list[str], runs: dict[str, dict], count: int) -> list[str]:
    """Balance likely loops/truncations with stable finished reasoning errors."""
    if count <= 0:
        return []
    truncated = []
    finished = []
    for key in ids:
        values = [rows[key] for rows in runs.values() if key in rows]
        truncations = sum(not bool(row.get("finished")) for row in values)
        repeats = sum(tail_repeat_ratio(str(row.get("response") or "")) for row in values) / max(len(values), 1)
        mean_tokens = sum(int(row.get("num_generated_tokens") or 0) for row in values) / max(len(values), 1)
        target = truncated if truncations else finished
        target.append((key, truncations, repeats, mean_tokens))
    truncated.sort(key=lambda row: (-row[1], -row[2], -row[3], row[0]))
    finished.sort(key=lambda row: (-row[3], -row[2], row[0]))
    take_truncated = min(len(truncated), (count + 1) // 2)
    take_finished = min(len(finished), count - take_truncated)
    chosen = [row[0] for row in truncated[:take_truncated]] + [row[0] for row in finished[:take_finished]]
    remaining = truncated[take_truncated:] + finished[take_finished:]
    remaining.sort(key=lambda row: (-row[2], -row[3], row[0]))
    chosen.extend(row[0] for row in remaining[:count - len(chosen)])
    return chosen


def render_examples(title: str, examples: list[dict]) -> list[str]:
    lines = [f"### {title}", ""]
    if not examples:
        return lines + ["None.", ""]
    for row in examples:
        lines.extend([f"#### `{row['example_id']}`", "", f"Problem: {row.get('problem') or '(snapshot text unavailable)'}", ""])
        for name, detail in row["runs"].items():
            lines.append(
                f"- **{name}:** {detail['category']}; predicted={detail['predicted']!r}; "
                f"tokens={detail['tokens']}; repeat={detail['tail_repeat_ratio']:.3f}"
            )
            lines.append(f"  Tail: `{detail['tail']}`")
        lines.append("")
    return lines


def main() -> None:
    args = arguments()
    checkpoint = {
        name: load_rows(args.round_dir / tag / "generations.jsonl")
        for name, tag in CHECKPOINT_RUNS.items()
    }
    termination = {
        name: load_rows(args.round_dir / tag / "generations.jsonl")
        for name, tag in TERM_RUNS.items()
    }
    checkpoint_examples = load_examples(args.checkpoint_examples)
    termination_examples = load_examples(args.termination_examples)
    comparisons = {}
    selected_examples = []
    for suffix in ("a", "b"):
        result = paired(checkpoint[f"r13_{suffix}"], checkpoint[f"rep_{suffix}"])
        comparisons[f"rep_vs_r13_{suffix}"] = {
            "shared": result["shared"], "r13_only": len(result["left_only_ids"]),
            "rep_only": len(result["right_only_ids"]), "both_wrong": len(result["both_wrong_ids"]),
        }
        ids = result["right_only_ids"][:args.max_examples] + result["left_only_ids"][:args.max_examples]
        runs = {f"r13_{suffix}": checkpoint[f"r13_{suffix}"], f"rep_{suffix}": checkpoint[f"rep_{suffix}"]}
        selected_examples.extend(example_record(key, checkpoint_examples, runs, args.excerpt_chars) for key in ids)

    shared_ids = set.intersection(*(set(rows) for rows in checkpoint.values()))
    stable_failure_ids = [
        key for key in sorted(shared_ids)
        if all(not rows[key]["correct"] for rows in checkpoint.values())
    ]
    stable_selected = representative_failures(stable_failure_ids, checkpoint, args.max_examples)
    stable_examples = [
        example_record(key, checkpoint_examples, checkpoint, args.excerpt_chars)
        for key in stable_selected
    ]
    term_shared = set.intersection(*(set(rows) for rows in termination.values()))
    term_failure_ids = [key for key in sorted(term_shared) if all(not rows[key]["correct"] for rows in termination.values())]
    term_selected = representative_failures(term_failure_ids, termination, args.max_examples)
    term_examples = [
        example_record(key, termination_examples, termination, args.excerpt_chars)
        for key in term_selected
    ]
    report = {
        "format": "eaimath-round32-failure-analysis-v1",
        "checkpoint_summaries": {name: summarize(rows) for name, rows in checkpoint.items()},
        "termination_summaries": {name: summarize(rows) for name, rows in termination.items()},
        "replicate_instability": {
            name: instability(checkpoint[f"{name}_a"], checkpoint[f"{name}_b"])
            for name in ("r13", "r31", "rep", "scale")
        },
        "paired": comparisons,
        "stable_checkpoint_failures": len(stable_failure_ids),
        "stable_termination_failures": len(term_failure_ids),
        "paired_flip_examples": selected_examples,
        "stable_checkpoint_examples": stable_examples,
        "stable_termination_examples": term_examples,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Round 32 raw failure inspection", "",
        "## Failure taxonomy", "",
        "```json", json.dumps({
            "checkpoint": report["checkpoint_summaries"],
            "termination": report["termination_summaries"],
            "replicate_instability": report["replicate_instability"],
            "paired": report["paired"],
            "stable_checkpoint_failures": report["stable_checkpoint_failures"],
            "stable_termination_failures": report["stable_termination_failures"],
        }, indent=2), "```", "",
    ]
    lines += render_examples("Paired R13/replication flips", selected_examples)
    lines += render_examples("Stable checkpoint failures", stable_examples)
    lines += render_examples("Stable 65k failures", term_examples)
    markdown = "\n".join(lines) + "\n"
    args.out_md.write_text(markdown)
    print(json.dumps({
        "checkpoint_summaries": report["checkpoint_summaries"],
        "termination_summaries": report["termination_summaries"],
        "replicate_instability": report["replicate_instability"],
        "paired": report["paired"],
        "stable_checkpoint_failures": report["stable_checkpoint_failures"],
        "stable_termination_failures": report["stable_termination_failures"],
        "markdown": str(args.out_md), "json": str(args.out_json),
    }, indent=2))
    if args.print_markdown:
        print("\n" + markdown)


if __name__ == "__main__":
    main()
