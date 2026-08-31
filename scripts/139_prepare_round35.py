#!/usr/bin/env python3
"""Freeze R35 training IDs, a genuinely project-disjoint MATH confirmation,
and paired full-context trajectories. No evaluation answer is used for fitting.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from eaimath.frontier35 import (DATA_REVISION, SOURCE, atomic_json, positions, problem_key,
                                sha256, single_sequence_ids)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if path.exists() and path.read_text() != text:
        raise ValueError(f"refusing to replace a frozen snapshot: {path}")
    tmp = path.with_suffix(".partial")
    tmp.write_text(text)
    tmp.replace(path)


def prepare(traces: Path, out: Path):
    from datasets import load_dataset
    from eaimath.answers import extract_answer
    from eaimath.data import MATH_SUBJECTS
    if (out / "snapshots.json").exists():
        report = json.loads((out / "snapshots.json").read_text())
        if report["traces_sha256"] != sha256(traces):
            raise ValueError("training file changed after snapshot freeze")
        for name, expected in report["files"].items():
            if sha256(out / name) != expected:
                raise ValueError(f"frozen snapshot changed: {name}")
        return
    # Every previous evaluation prompt is excluded, including historical
    # holdout reuse. Missing old generations are covered by the canonical
    # reset snapshots and the entire MATH-500 test set below.
    blocked = set()
    for path in sorted(Path("data/r27_reset").glob("*.jsonl")):
        for row in jsonl(path):
            if row.get("problem"):
                blocked.add(problem_key(row["problem"]))
    # The frozen 560-row checkpoint includes every MATH-500 problem.
    evaluation_blocked = set(blocked)
    for path in sorted(Path("experiments").rglob("generations.jsonl")):
        for row in jsonl(path):
            if not row.get("problem"):
                continue
            key = problem_key(row["problem"])
            blocked.add(key)
            source = str(row.get("source", "")).lower()
            if source.startswith(("math500", "aime", "hmmt")):
                evaluation_blocked.add(key)
    unique, all_trace_keys = {}, set()
    rejected = 0
    for row in jsonl(traces):
        problem = str(row.get("problem", "")).strip()
        if problem:
            all_trace_keys.add(problem_key(problem))
        if row.get("correct") is False or row.get("finished") is False:
            rejected += 1
            continue
        completion = str(row.get("completion") or row.get("response") or "").strip()
        answer = str(row.get("answer") or extract_answer(completion) or "").strip()
        if problem and completion and answer:
            unique.setdefault(problem_key(problem), {"problem": problem, "answer": answer, "completion": completion})
    # Previous TRAIN rollouts are reusable training data, not held-out tests.
    eligible = sorted((k, v) for k, v in unique.items() if k not in evaluation_blocked)
    random.Random(3501).shuffle(eligible)
    if len(eligible) < 384:
        raise ValueError(f"need 384 training-only problems, found {len(eligible)} after exclusion")
    selected = eligible[:384]
    examples, gold = [], []
    for i, (key, row) in enumerate(selected):
        example = {"example_id": f"r35-train:{key[:16]}", "problem": row["problem"],
                   "answer": row["answer"], "source": "r35_train",
                   "metadata": {"problem_sha256": key, "split": "validation" if i < 64 else "train"}}
        examples.append(example)
        gold.append({**example, "completion": row["completion"]})
    write_rows(out / "rollout.jsonl", examples)
    write_rows(out / "gold.jsonl", gold)
    blocked.update(all_trace_keys)
    confirmation, counts = [], {}
    for subject in MATH_SUBJECTS:
        rows = list(load_dataset("EleutherAI/hendrycks_math", subject, split="test", revision=DATA_REVISION))
        random.Random(f"r35-confirm-{subject}").shuffle(rows)
        chosen = []
        for row in rows:
            key = problem_key(row["problem"])
            answer = extract_answer(row["solution"])
            if key in blocked or not answer:
                continue
            blocked.add(key)
            chosen.append({"example_id": f"r35-confirm:{key[:16]}", "problem": row["problem"],
                           "answer": answer, "source": f"math_test_{subject}",
                           "metadata": {"subject": subject, "level": row.get("level"), "problem_sha256": key}})
            if len(chosen) == 40:
                break
        if len(chosen) != 40:
            raise ValueError(f"not enough unused confirmation examples: {subject}")
        counts[subject] = len(chosen)
        confirmation.extend(chosen)
    random.Random(3502).shuffle(confirmation)
    write_rows(out / "confirmation.jsonl", confirmation)
    atomic_json(out / "snapshots.json", {
        "format": "eaimath-r35-snapshots-v1", "traces_sha256": sha256(traces),
        "dataset": "EleutherAI/hendrycks_math", "revision": DATA_REVISION,
        "training_unique": len(unique), "training_eligible": len(eligible),
        "explicitly_rejected_training_rows": rejected,
        "train_problems": 320, "validation_problems": 64, "confirmation": counts,
        "caveat": "Project-disjoint MATH test subset, not guaranteed absent from Qwen pretraining; old MATH500 excluded.",
        "files": {n: sha256(out / n) for n in ("rollout.jsonl", "gold.jsonl", "confirmation.jsonl")},
    })


def trajectories(out: Path, generations: Path):
    from eaimath.data import MATH_PROMPT
    from eaimath.model import load_tokenizer
    import torch
    tokenizer = load_tokenizer(str(SOURCE))
    gold = jsonl(out / "gold.jsonl")
    generated = jsonl(generations)
    lookup = {r["example_id"]: r for r in generated}
    if len(lookup) != len(generated) or set(lookup) != {r["example_id"] for r in gold}:
        raise ValueError("rollout IDs incomplete/duplicate/wrong")
    records, excluded = [], []
    for row in gold:
        prompt = single_sequence_ids(tokenizer.apply_chat_template(
            [{"role": "user", "content": MATH_PROMPT.format(problem=row["problem"])}],
            tokenize=True, add_generation_prompt=True))
        result = lookup[row["example_id"]]
        for origin, text in (("gold", row["completion"]), ("student", result.get("response", ""))):
            completion = single_sequence_ids(tokenizer(text, add_special_tokens=False), allow_empty=True)
            # Never take an 8k prefix of a 32k failure. If unexpectedly above
            # the frozen 40k context cap, exclude and report the WHOLE record.
            if len(completion) < 3 or len(prompt) + len(completion) > 40000:
                excluded.append({"id": row["example_id"], "origin": origin, "tokens": len(completion)})
                continue
            records.append({"id": row["example_id"], "split": row["metadata"]["split"],
                            "origin": origin, "anchor": origin == "student" and bool(result["correct"]),
                            "student_correct": bool(result["correct"]),
                            "input_ids": torch.tensor(prompt + completion, dtype=torch.int32),
                            "positions": positions(len(prompt), len(completion)),
                            "prompt_tokens": len(prompt), "response_tokens": len(completion)})
    report = {"format": "eaimath-r35-trajectories-v1", "snapshot_sha256": sha256(out / "gold.jsonl"),
              "generations_sha256": sha256(generations), "sequences": len(records), "excluded": excluded,
              "correct_rollouts": sum(bool(r["correct"]) for r in generated),
              "failed_rollouts": sum(not bool(r["correct"]) for r in generated),
              "failed_train_rollouts": sum(not bool(lookup[r["example_id"]]["correct"]) for r in gold if r["metadata"]["split"] == "train"),
              "failed_validation_rollouts": sum(not bool(lookup[r["example_id"]]["correct"]) for r in gold if r["metadata"]["split"] == "validation"),
              "guard_power_warning": sum(not bool(lookup[r["example_id"]]["correct"]) for r in gold if r["metadata"]["split"] == "train") < 16,
              "positions_after_8k": sum(p >= 8192 for r in records for p in r["positions"]),
              "positions_after_24k": sum(p >= 24576 for r in records for p in r["positions"]),
              "max_context": max(len(r["input_ids"]) for r in records),
              "train_ids": sorted({r["id"] for r in records if r["split"] == "train"}),
              "validation_ids": sorted({r["id"] for r in records if r["split"] == "validation"})}
    if set(report["train_ids"]) & set(report["validation_ids"]):
        raise ValueError("trajectory split leakage")
    path = out / "trajectories.pt"
    if path.exists() and (out / "trajectories.json").exists():
        if json.loads((out / "trajectories.json").read_text()) != report:
            raise ValueError("paired trajectory contract changed")
        return
    tmp = path.with_suffix(".partial")
    torch.save({"records": records, "report": report}, tmp)
    tmp.replace(path)
    atomic_json(out / "trajectories.json", report)
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("snapshots", "trajectories"))
    p.add_argument("--traces", type=Path, default=Path("data/traces.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/r35"))
    p.add_argument("--generations", type=Path)
    a = p.parse_args()
    prepare(a.traces, a.out) if a.command == "snapshots" else trajectories(a.out, a.generations)


if __name__ == "__main__":
    main()
