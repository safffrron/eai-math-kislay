#!/usr/bin/env python3
"""Freeze Round-37 training problems and deployment-conditioned windows."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from eaimath.answers import extract_answer
from eaimath.frontier37 import DATA, atomic_json, critical_window, problem_key, select_windows, sha256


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
    # All 335 IDs were exposed in R36. This is an operational dev/audit split,
    # NOT a new holdout. Freeze before looking at any revised model's scores.
    hard = jsonl(Path("data/r36/rimo335.jsonl"))
    if len(hard) != 335 or len({row["example_id"] for row in hard}) != 335:
        raise ValueError("expected 335 unique retained RIMO examples")
    random.Random(3710).shuffle(hard)
    write_frozen(out / "hard_dev100.jsonl", hard[:100])
    write_frozen(out / "hard_audit235.jsonl", hard[100:])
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
        "hard_split": "R36-exposed RIMO: 100 development / 235 post-nomination audit; not unseen",
        "files": {name: sha256(out / name) for name in (
            "rollout.jsonl", "gold.jsonl", "hard_dev100.jsonl", "hard_audit235.jsonl")},
    }
    atomic_json(report_path, report)
    print(json.dumps(report, indent=2))


def windows(out: Path, generations: list[Path], source: str, max_records: int) -> None:
    import torch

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
    candidates, excluded = [], []
    for generation_path in generations:
        seed_tag = generation_path.parent.name
        rows = jsonl(generation_path)
        lookup = {str(row["example_id"]): row for row in rows}
        if len(lookup) != len(rows) or set(lookup) != set(examples):
            raise ValueError(f"rollout population is incomplete or duplicated: {generation_path}")
        for example_id, example in examples.items():
            row = lookup[example_id]
            prompt, response_ids = row.get("prompt_token_ids"), row.get("generated_token_ids")
            if not isinstance(prompt, list) or not isinstance(response_ids, list) or not prompt:
                raise ValueError(f"{example_id}: exact rollout token IDs required; use --record-token-ids")
            if len(response_ids) != row["num_generated_tokens"] or len(prompt) != row["num_prompt_tokens"]:
                raise ValueError(f"{example_id}: recorded token lengths do not match generation")
            if len(response_ids) < 17:
                excluded.append({"record_id": f"{seed_tag}:{example_id}", "reason": "fewer than 16 next-token targets",
                                 "generated_tokens": len(response_ids)})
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
    failures = [row for row in candidates if not row["correct"] or not row["finished"]]
    anchors = [row for row in candidates if row["correct"] and row["finished"]]
    cap = min(max_records, 320)
    selected = select_windows(candidates, train_limit=cap * 4 // 5, validation_limit=cap // 5)
    if len(selected) < 128:
        raise ValueError(f"only {len(selected)} usable deployment windows")
    if not any(row["split"] == "validation" for row in selected):
        raise ValueError("window selection produced no validation population")
    payload = {
        "format": "eaimath-r37-windows-v2",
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
        "excluded_short_paths": excluded,
        "unique_examples": len({row["example_id"] for row in selected}),
        "train_records": sum(row["split"] == "train" for row in selected),
        "validation_records": sum(row["split"] == "validation" for row in selected),
        "failures_available": len(failures),
        "anchors_available": len(anchors),
        "regions": counts,
        "split_regions": {split: dict(Counter(r["region"] for r in selected if r["split"] == split))
                          for split in ("train", "validation")},
        "unique_failure_examples": {
            split: len({r["example_id"] for r in selected if r["split"] == split and not (r["correct"] and r["finished"])})
            for split in ("train", "validation")},
        "token_provenance": "exact vLLM IDs; no decode/re-tokenize; stop tokens retained",
        "generation_sha256": generation_hashes,
        "sha256": sha256(target),
        "cache_bytes": target.stat().st_size,
    }
    report["hazard_population_adequate"] = (
        report["unique_failure_examples"]["train"] >= 16
        and report["unique_failure_examples"]["validation"] >= 4)
    if not report["hazard_population_adequate"]:
        print("WARNING: too few independent failure examples to close the hazard hypothesis; KD/anchor results remain useful")
    atomic_json(report_path, report)
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "windows"))
    parser.add_argument("--traces", type=Path, default=Path("data/traces.jsonl"))
    parser.add_argument("--out", type=Path, default=DATA)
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
