#!/usr/bin/env python3
"""Exercise Round-27 tokenizer and vLLM contracts without loading a model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eaimath.generate import build_chat_prompts
from eaimath.model import load_tokenizer, tokenizer_special_token_metadata
from eaimath.vllm_backend import build_sampling_params


STOP_TOKEN_IDS = [248044, 248046]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--b-keep-ids", type=Path, required=True)
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"ROUND-27 RUNTIME CONTRACT FAILED: {message}")


def main() -> None:
    args = parse_args()
    tokenizer = load_tokenizer(str(args.source))
    metadata = tokenizer_special_token_metadata(tokenizer)
    # This is the operation that previously failed late in provenance capture.
    json.dumps(metadata, sort_keys=True)

    prompts = build_chat_prompts(
        tokenizer,
        ["Return the integer 1 in a boxed final answer."],
        enable_thinking=True,
    )
    require(len(prompts) == 1 and bool(prompts[0]), "Qwen chat template produced no prompt")

    raw_keep_ids = json.loads(args.b_keep_ids.read_text())
    require(isinstance(raw_keep_ids, list), "B keep-id artifact is not a JSON list")
    keep_ids = [int(value) for value in raw_keep_ids]
    require(bool(keep_ids), "B keep-id artifact is empty")
    require(len(keep_ids) == len(set(keep_ids)), "B keep-id artifact contains duplicates")
    missing_stops = sorted(set(STOP_TOKEN_IDS) - set(keep_ids))
    require(not missing_stops, f"B vocabulary is missing stop ids {missing_stops}")
    require(max(keep_ids) < len(tokenizer), "B keep-id artifact exceeds tokenizer vocabulary")
    for token_id in STOP_TOKEN_IDS:
        require(
            tokenizer.convert_ids_to_tokens(token_id) is not None,
            f"tokenizer cannot resolve stop id {token_id}",
        )

    # Instantiate every materially different SamplingParams shape used by the
    # overnight suite. This checks seed, explicit/implicit stopping, 65k caps,
    # penalties, and the 30k-token B allow-list against Pandu's exact vLLM.
    contracts = {
        "current_b_explicit": build_sampling_params(
            max_new_tokens=32768,
            temperature=0.0,
            top_p=0.95,
            top_k=20,
            presence_penalty=0.0,
            repetition_penalty=1.20,
            seed=2700,
            allowed_token_ids=keep_ids,
            stop_token_ids=STOP_TOKEN_IDS,
        ),
        "current_c_implicit": build_sampling_params(
            max_new_tokens=32768,
            temperature=0.0,
            top_p=0.95,
            top_k=20,
            presence_penalty=0.0,
            repetition_penalty=1.20,
            seed=2700,
        ),
        "termination_b": build_sampling_params(
            max_new_tokens=65536,
            temperature=0.0,
            top_p=0.95,
            top_k=20,
            presence_penalty=0.0,
            repetition_penalty=1.20,
            seed=2700,
            allowed_token_ids=keep_ids,
            stop_token_ids=STOP_TOKEN_IDS,
        ),
        "qwen_sampled_b": build_sampling_params(
            max_new_tokens=65536,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            presence_penalty=1.5,
            repetition_penalty=1.0,
            seed=2701,
            allowed_token_ids=keep_ids,
            stop_token_ids=STOP_TOKEN_IDS,
        ),
    }
    explicit = contracts["current_b_explicit"]
    require(
        set(getattr(explicit, "stop_token_ids", []) or []) == set(STOP_TOKEN_IDS),
        "vLLM did not retain the explicit Qwen stop ids",
    )
    require(
        len(getattr(explicit, "allowed_token_ids", []) or []) == len(keep_ids),
        "vLLM did not retain the B vocabulary allow-list",
    )
    sampled = contracts["qwen_sampled_b"]
    require(getattr(sampled, "seed", None) == 2701, "vLLM did not retain request seed")

    print(json.dumps({
        "status": "PASS",
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_size": len(tokenizer),
        "eos_token_id": metadata["eos_token_id"],
        "pad_token_id": metadata["pad_token_id"],
        "additional_special_tokens": metadata["additional_special_tokens"],
        "b_keep_ids": len(keep_ids),
        "stop_token_ids": STOP_TOKEN_IDS,
        "sampling_contracts": sorted(contracts),
    }, indent=2, sort_keys=True))
    print("Round 27 tokenizer/vLLM runtime contract passed.")


if __name__ == "__main__":
    main()
