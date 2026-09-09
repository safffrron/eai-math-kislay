#!/usr/bin/env python3
"""Verified BF16 full solutions and exact student-prefix continuations, matched by problem."""
import argparse
import json
from pathlib import Path

from eaimath.frontier38 import *


def generate(args):
    from vllm import LLM
    from eaimath.answers import answers_match, extract_answer
    from eaimath.model import load_tokenizer
    from eaimath.vllm_backend import build_sampling_params
    rows = read_rows(args.rollouts)
    failures = [r for r in rows if not (r["correct"] and r["finished"])][args.shard::args.shards]
    out = EVIDENCE / "repairs" / f"shard{args.shard}of{args.shards}"
    out.mkdir(parents=True, exist_ok=True)
    pending = [r for r in failures if not (out / (r["example_id"].replace(":", "_")+".json")).exists()]
    if not pending:
        return
    tokenizer = load_tokenizer(str(SOURCE))
    keep = json.loads(Path(str(XGDN)+".keep_ids.json").read_text())
    llm = LLM(model=str(SOURCE), dtype="bfloat16", gpu_memory_utilization=.92,
              max_model_len=36864, max_num_seqs=32, trust_remote_code=True, seed=3805)
    params = build_sampling_params(max_new_tokens=32768, temperature=1., top_p=1., top_k=-1,
              presence_penalty=0., repetition_penalty=1., seed=3805,
              allowed_token_ids=keep, stop_token_ids=(248044, 248046))
    for start in range(0, len(pending), 8):
        batch = pending[start:start+8]
        requests, metadata = [], []
        for row in batch:
            prompt, generated = row["prompt_token_ids"], row["generated_token_ids"]
            if not prompt or generated is None:
                raise RuntimeError("student raw token IDs missing")
            for cut in (0, 128, 512):
                if cut and len(generated) < cut+16:
                    continue
                prefix = prompt + generated[:cut]
                if len(prefix) + 32768 > 36864:
                    continue
                requests.append({"prompt_token_ids": prefix})
                metadata.append((row, cut, prefix))
        outputs = llm.generate(requests, params) if requests else []
        results = {r["example_id"]: [] for r in batch}
        for result, (row, cut, prefix) in zip(outputs, metadata):
            completion = result.outputs[0]
            text = tokenizer.decode(prefix[len(row["prompt_token_ids"]):], skip_special_tokens=False) + completion.text
            correct = answers_match(extract_answer(text), row["gold"])
            results[row["example_id"]].append({"cut": cut, "prefix_ids": prefix,
                "continuation_ids": list(completion.token_ids), "response": completion.text,
                "correct": correct, "finished": completion.finish_reason != "length"})
        for row in batch:
            atomic_json(out / (row["example_id"].replace(":", "_")+".json"),
                        {"example_id": row["example_id"], "attempts": results[row["example_id"]]})
        print(f"[R38 repair] {min(start+8,len(pending))}/{len(pending)} failures in shard {args.shard+1}/{args.shards}", flush=True)


def supervised_record(example_id, prefix, continuation, keep, count, region):
    # Supervise the initial repair decision, not the already-failed prefix.
    positions = [i for i, token in enumerate(continuation[:1024]) if token in keep][:count]
    if len(positions) < count:
        return None
    stop = positions[-1]+1
    full = prefix + continuation[:stop]
    return {"example_id": example_id, "ids": full,
            "positions": [len(prefix)+p-1 for p in positions],
            "targets": [continuation[p] for p in positions], "region": region}


def assemble(args):
    keep = set(json.loads(Path(str(XGDN)+".keep_ids.json").read_text()))
    rollouts = read_rows(args.rollouts)
    paired = []
    failures = []
    for path in sorted((EVIDENCE / "repairs").glob("shard*/*.json")):
        row = json.loads(path.read_text())
        failures.append(row)
        good = [a for a in row["attempts"] if a["correct"] and a["finished"]]
        full = next((a for a in good if a["cut"] == 0), None)
        repairs = [a for a in good if a["cut"] > 0]
        if not full or not repairs:
            continue
        repair = min(repairs, key=lambda a: a["cut"])
        count = min(512, *(sum(t in keep for t in a["continuation_ids"][:1024]) for a in (full, repair)))
        if count < 128:
            continue
        pair = [supervised_record(row["example_id"], a["prefix_ids"], a["continuation_ids"], keep, count, "repair")
                for a in (full, repair)]
        if all(pair):
            paired.append(pair)
    # Deterministic problem-level split; neither eval nor data yield selects a loss.
    paired.sort(key=lambda pair: hashlib.sha256(pair[0]["example_id"].encode()).hexdigest())
    anchors = []
    for row in rollouts:
        if not (row["correct"] and row["finished"]):
            continue
        continuation = row["generated_token_ids"]
        count = min(512, sum(t in keep for t in continuation[:1024]))
        if count >= 128:
            anchors.append(supervised_record(row["example_id"], row["prompt_token_ids"], continuation, keep, count, "anchor"))
    anchors = anchors[:len(paired)//2]
    enough = len(paired) >= 128 and len(anchors) >= 32
    for index, arm in enumerate(("full_solution", "prefix_repair")):
        records = [p[index] for p in paired]
        val_count = max(16, len(records)//8)
        anchor_val = max(4, len(anchors)//8)
        for split, selected in (("train", records[val_count:]+anchors[anchor_val:]),
                                ("val", records[:val_count]+anchors[:anchor_val])):
            write_rows(DATA / f"b_{arm}_{split}.jsonl", selected)
    report = {"failures_attempted": len(failures), "matched_unique_repairs": len(paired),
              "anchors": len(anchors), "adequate": enough,
              "training_allowed": enough, "minimum_matched_repairs": 128,
              "matched_supervised_tokens": sum(len(p[0]["targets"]) for p in paired),
              "note": "Both arms use the same BF16 teacher, questions and number of supervised tokens. Prefix repair uses no privileged answer/hint."}
    atomic_json(EVIDENCE / "repair-yield.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["generate", "assemble"])
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    (generate if args.mode == "generate" else assemble)(args)
