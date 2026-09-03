#!/usr/bin/env python3
"""Freeze Round-37 training problems and deployment-conditioned windows."""
from __future__ import annotations

import argparse
import json
import random
from collections.abc import Mapping
from pathlib import Path

from eaimath.answers import extract_answer
from eaimath.data import MATH_PROMPT
from eaimath.frontier37 import atomic_json, critical_window, problem_key, sha256


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_frozen(path: Path, rows: list[dict]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if path.exists() and path.read_text() != text:
        raise ValueError(f"refusing to mutate frozen snapshot: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(text)
    temporary.replace(path)


def snapshot(traces: Path, out: Path, count: int, seed: int) -> None:
    report_path = out / "snapshot.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report["traces_sha256"] != sha256(traces):
            raise ValueError("Round-37 trace source changed after freeze")
        for name, digest in report["files"].items():
            if sha256(out / name) != digest:
                raise ValueError(f"frozen Round-37 file changed: {name}")
        print(json.dumps(report, indent=2))
        return
    blocked: set[str] = set()
    for root in (Path("data/r27_reset"), Path("data/r36")):
        if not root.exists():
            continue
        for path in root.glob("*.jsonl"):
            for row in jsonl(path):
                problem = str(row.get("problem") or "").strip()
                if problem:
                    blocked.add(problem_key(problem))
    unique: dict[str, dict] = {}
    malformed = 0
    for row in jsonl(traces):
        problem = str(row.get("problem") or "").strip()
        completion = str(row.get("completion") or row.get("response") or "").strip()
        answer = str(row.get("answer") or "").strip() or str(extract_answer(completion) or "")
        if not problem or not completion or not answer or row.get("correct") is False:
            malformed += 1
            continue
        key = problem_key(problem)
        if key in blocked:
            continue
        unique.setdefault(key, {"problem": problem, "answer": answer, "completion": completion})
    if len(unique) < count:
        raise ValueError(f"need {count} leakage-filtered traces, found {len(unique)}")
    # Deliberately enrich long trajectories while retaining a random stratum.
    values = list(unique.items())
    longest = sorted(values, key=lambda item: (-len(item[1]["completion"]), item[0]))[: count * 2 // 3]
    used = {key for key, _ in longest}
    remainder = [item for item in values if item[0] not in used]
    random.Random(seed).shuffle(remainder)
    selected = longest + remainder[: count - len(longest)]
    random.Random(seed + 1).shuffle(selected)
    rows, gold = [], []
    validation_ids = set(range(64))
    for index, (key, row) in enumerate(selected):
        example = {
            "example_id": f"r37-train:{index:04d}:{key[:12]}",
            "problem": row["problem"],
            "answer": row["answer"],
            "source": "r37_leakage_filtered_trace",
            "metadata": {
                "problem_sha256": key,
                "split": "validation" if index in validation_ids else "train",
                "selection": "long" if key in used else "random",
            },
        }
        rows.append(example)
        gold.append({**example, "completion": row["completion"]})
    write_frozen(out / "rollout.jsonl", rows)
    write_frozen(out / "gold.jsonl", gold)
    report = {
        "format": "eaimath-r37-snapshot-v1",
        "traces": str(traces),
        "traces_sha256": sha256(traces),
        "eligible_unique": len(unique),
        "selected": len(rows),
        "long_stratum": sum(row["metadata"]["selection"] == "long" for row in rows),
        "random_stratum": sum(row["metadata"]["selection"] == "random" for row in rows),
        "train_examples": sum(row["metadata"]["split"] == "train" for row in rows),
        "validation_examples": sum(row["metadata"]["split"] == "validation" for row in rows),
        "blocked_evaluation_problems": len(blocked),
        "malformed_or_ineligible": malformed,
        "seed": seed,
        "files": {name: sha256(out / name) for name in ("rollout.jsonl", "gold.jsonl")},
    }
    atomic_json(report_path, report)
    print(json.dumps(report, indent=2))


def windows(out: Path, generations: list[Path], source: str, max_records: int) -> None:
    import torch
    from eaimath.model import load_tokenizer

    target = out / "windows.pt"
    report_path = out / "windows.json"
    generation_hashes = {str(path): sha256(path) for path in generations}
    if target.exists() and report_path.exists():
        report = json.loads(report_path.read_text())
        if report["generation_sha256"] != generation_hashes or report["sha256"] != sha256(target):
            raise ValueError("Round-37 window inputs changed after freeze")
        print(json.dumps(report, indent=2))
        return
    examples = {row["example_id"]: row for row in jsonl(out / "rollout.jsonl")}
    gold = {row["example_id"]: row for row in jsonl(out / "gold.jsonl")}
    tokenizer = load_tokenizer(source)
    candidates = []
    for generation_path in generations:
        seed_tag = generation_path.parent.name
        rows = jsonl(generation_path)
        lookup = {str(row["example_id"]): row for row in rows}
        if len(lookup) != len(rows) or set(lookup) != set(examples):
            raise ValueError(f"rollout population is incomplete or duplicated: {generation_path}")
        for example_id, example in examples.items():
            row = lookup[example_id]
            response = str(row.get("response") or "").strip()
            if not response:
                continue
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": MATH_PROMPT.format(problem=example["problem"])}],
                tokenize=True,
                add_generation_prompt=True,
            )
            if isinstance(prompt, Mapping):
                prompt = prompt["input_ids"]
            if hasattr(prompt, "tolist"):
                prompt = prompt.tolist()
            if prompt and isinstance(prompt[0], list):
                prompt = prompt[0]
            response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
            if len(response_ids) < 4:
                continue
            decision = critical_window(
                response_ids,
                finished=bool(row.get("finished")),
                correct=bool(row.get("correct")),
                max_window=1024,
            )
            start = len(prompt) + decision["start"]
            stop = len(prompt) + decision["stop"]
            full = [int(token) for token in prompt] + [int(token) for token in response_ids]
            candidates.append(
                {
                    "record_id": f"{seed_tag}:{example_id}",
                    "example_id": example_id,
                    "split": example["metadata"]["split"],
                    "seed_tag": seed_tag,
                    "correct": bool(row.get("correct")),
                    "finished": bool(row.get("finished")),
                    "region": decision["region"],
                    "loop_onset": decision["loop_onset"],
                    "repeat_offsets": decision["repeat_offsets"],
                    "full_ids": torch.tensor(full, dtype=torch.int32),
                    "window_start": start,
                    "window_stop": stop,
                    "response_start": len(prompt),
                    "response_tokens": len(response_ids),
                    "gold_completion_chars": len(gold[example_id]["completion"]),
                }
            )
    # Failure paths are the rare causal population.  Keep all available up to
    # 224, then fill with long correct anchors to a bounded 320 records.
    failures = [row for row in candidates if not row["correct"] or not row["finished"]]
    anchors = [row for row in candidates if row["correct"] and row["finished"]]
    failures.sort(key=lambda row: (row["split"] != "validation", row["region"] != "loop", -row["response_tokens"], row["record_id"]))
    anchors.sort(key=lambda row: (row["split"] != "validation", -row["response_tokens"], row["record_id"]))
    selected = failures[:224]
    selected.extend(anchors[: max(0, min(max_records, 320) - len(selected))])
    if len(selected) < 128:
        raise ValueError(f"only {len(selected)} usable deployment windows")
    if not any(row["split"] == "validation" for row in selected):
        raise ValueError("window selection produced no validation population")
    payload = {
        "format": "eaimath-r37-windows-v1",
        "snapshot_sha256": sha256(out / "rollout.jsonl"),
        "generation_sha256": generation_hashes,
        "records": selected,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".partial")
    torch.save(payload, temporary)
    temporary.replace(target)
    counts: dict[str, int] = {}
    for row in selected:
        counts[row["region"]] = counts.get(row["region"], 0) + 1
    report = {
        "format": payload["format"],
        "records": len(selected),
        "unique_examples": len({row["example_id"] for row in selected}),
        "train_records": sum(row["split"] == "train" for row in selected),
        "validation_records": sum(row["split"] == "validation" for row in selected),
        "failures_available": len(failures),
        "anchors_available": len(anchors),
        "regions": counts,
        "generation_sha256": generation_hashes,
        "sha256": sha256(target),
        "cache_bytes": target.stat().st_size,
    }
    atomic_json(report_path, report)
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "windows"))
    parser.add_argument("--traces", type=Path, default=Path("data/traces.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/r37"))
    parser.add_argument("--count", type=int, default=384)
    parser.add_argument("--seed", type=int, default=3701)
    parser.add_argument("--source", default="checkpoints/r14_qwen3.5_short2500")
    parser.add_argument("--generations", type=Path, nargs="*", default=[])
    parser.add_argument("--max-records", type=int, default=320)
    args = parser.parse_args()
    if args.action == "snapshot":
        snapshot(args.traces, args.out, args.count, args.seed)
    else:
        if len(args.generations) != 2:
            parser.error("windows requires exactly two --generations files")
        windows(args.out, args.generations, args.source, args.max_records)


if __name__ == "__main__":
    main()
