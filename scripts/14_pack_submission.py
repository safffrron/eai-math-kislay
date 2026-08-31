#!/usr/bin/env python3
"""Pack Round 8's calibrated GPTQ checkpoint into the real Bucket-B artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import torch

from eaimath.artifact import (
    add_input_embedding_extension,
    dequantize_gptq_model,
    pack_model_state,
    read_trace_corpus,
    save_artifact,
)
from eaimath.buckets import BY_NAME
from eaimath.embedding_predictor import fit_token_predictor
from eaimath.model import load_tokenizer
from eaimath.pack import state_dict_bytes
from eaimath.vocab import build_keep_set, token_frequencies


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gptq-model", type=Path, required=True)
    parser.add_argument("--vocab-corpus", type=Path, nargs="+", required=True)
    parser.add_argument("--vocab-size", type=int, default=30_000)
    parser.add_argument(
        "--vocab-keep-file", type=Path,
        help="Reuse exact retained IDs rather than rerank them; isolates precision changes.",
    )
    parser.add_argument(
        "--input-vocab-size",
        type=int,
        help="Store a larger input vocabulary while keeping --vocab-size as the output set.",
    )
    parser.add_argument("--input-extension-bits", type=int, choices=(2, 3, 4, 6, 8), default=4)
    parser.add_argument(
        "--vocab-strategy",
        choices=("frequency", "problem-first"),
        default="frequency",
        help="Rank all train trace text by frequency, or first retain every token "
        "seen in train problem statements before filling from completions.",
    )
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument(
        "--embedding-predictor",
        choices=("none", "token272"),
        default="none",
        help="Optionally store a sub-megabyte tokenizer-derived predictor for omitted rows.",
    )
    parser.add_argument("--predictor-samples", type=int, default=65_536)
    parser.add_argument("--predictor-device", default="cpu")
    parser.add_argument("--lossless-codec", choices=("none", "zlib"), default="none")
    parser.add_argument("--zlib-level", type=int, choices=range(1, 10), default=6)
    parser.add_argument(
        "--ceiling-bytes",
        type=int,
        help=(
            "Physical artifact ceiling. Omit to preserve the historical Bucket-B "
            "denominator used by Rounds 9-33; later denominator-reset rounds must "
            "pass their audited byte ceiling explicitly."
        ),
    )
    return parser.parse_args()


def validate_source(path: Path) -> tuple[dict, dict[str, int], str]:
    config_path = path / "experiment_config.json"
    if not config_path.is_file():
        raise SystemExit(f"GPTQ source has no experiment_config.json: {path}")
    config = json.loads(config_path.read_text())
    bits = config.get("bits")
    if not isinstance(bits, dict) or set(bits) != {"mlp", "linear_attn", "full_attn", "embed"}:
        raise SystemExit(f"GPTQ source has invalid bits mapping: {bits}")
    recipe = f"m{bits['mlp']}l{bits['linear_attn']}a{bits['full_attn']}e{bits['embed']}"
    if not re.fullmatch(r"m\d+l\d+a\d+e\d+", recipe):
        raise SystemExit(f"could not derive a physical recipe from bits={bits}")
    if set(config.get("gptq_components", [])) != {"mlp", "linear_attn"}:
        raise SystemExit(
            "source must have calibrated GPTQ for both MLP and linear attention; "
            f"found {config.get('gptq_components')}"
        )
    if config.get("activation_order") != "gar":
        raise SystemExit(
            "physical packing requires a validated GAR source, "
            f"found {config.get('activation_order')}"
        )
    return config, {name: int(value) for name, value in bits.items()}, recipe


def frozen_keep_set(path: Path, counts, tokenizer, target: int) -> dict:
    raw = path.read_bytes()
    ids = json.loads(raw)
    if not isinstance(ids, list) or len(ids) != target:
        raise ValueError(f"frozen keep set must contain exactly {target} IDs")
    vocab = tokenizer.get_vocab()
    known = set(vocab.values())
    if any(type(value) is not int or value not in known for value in ids):
        raise ValueError("frozen keep set contains invalid token IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("frozen keep set contains duplicate IDs")
    required = set(getattr(tokenizer, "all_special_ids", []) or [])
    if not required.issubset(ids):
        raise ValueError("frozen keep set omits tokenizer special tokens")
    total = sum(counts.values())
    coverage = sum(counts[key] for key in ids) / total if total else 1.0
    return {
        "keep_ids": ids, "kept": len(ids), "original_vocab": len(vocab),
        "target_size": target, "observed_distinct": len(counts),
        "token_coverage": coverage, "dropped_token_mass": 1.0 - coverage,
        "frozen_keep_file": str(path), "frozen_keep_sha256": hashlib.sha256(raw).hexdigest(),
    }


def main() -> None:
    args = parse_args()
    if args.vocab_size < 1_000:
        raise SystemExit("--vocab-size is implausibly small")
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite existing artifact: {args.out}")
    source_config, recipe_bits, recipe = validate_source(args.gptq_model)
    ceiling = (
        int(args.ceiling_bytes)
        if args.ceiling_bytes is not None
        else int(BY_NAME["B"].high_gb * 1e9)
    )
    if ceiling <= 0:
        raise SystemExit("--ceiling-bytes must be positive")

    print("[1/5] building a train-only vocabulary keep-set")
    problems, completions, corpus_stats = read_trace_corpus(args.vocab_corpus)
    tokenizer = load_tokenizer(str(args.gptq_model), cache_dir=args.cache_dir)
    counts = token_frequencies(problems + completions, tokenizer)
    priority = token_frequencies(problems, tokenizer) if args.vocab_strategy == "problem-first" else None
    if args.vocab_keep_file is not None:
        try:
            keep = frozen_keep_set(args.vocab_keep_file, counts, tokenizer, args.vocab_size)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"invalid frozen vocabulary: {exc}") from exc
    else:
        keep = build_keep_set(
            counts, tokenizer, args.vocab_size, priority_counts=priority,
        )
    input_keep = keep
    if args.input_vocab_size is not None:
        if args.input_vocab_size <= args.vocab_size:
            raise SystemExit("--input-vocab-size must exceed --vocab-size")
        input_keep = build_keep_set(
            counts,
            tokenizer,
            args.input_vocab_size,
            priority_counts=priority,
        )
        if not set(keep["keep_ids"]).issubset(input_keep["keep_ids"]):
            raise SystemExit("larger input keep-set did not contain the output keep-set")
    keep_path = args.out.with_suffix(args.out.suffix + ".keep_ids.json")
    keep_path.parent.mkdir(parents=True, exist_ok=True)
    keep_path.write_text(json.dumps(keep["keep_ids"]))
    print(
        f"      {keep['original_vocab']:,} -> {keep['kept']:,}; "
        f"training-token coverage={keep.get('token_coverage', 0):.6f}; "
        f"{corpus_stats['usable']} verified traces; strategy={args.vocab_strategy}; "
        f"priority rows={keep.get('priority_added', 0):,}"
    )

    print("[2/5] loading and dequantizing the portable GPTQ Torch backend")
    started = time.time()
    loaded, model, replaced, exact_weights, capture_error = dequantize_gptq_model(
        args.gptq_model
    )
    print(
        f"      captured {replaced} GPTQ linear modules in "
        f"{(time.time() - started) / 60:.1f} min; exact-code error={capture_error:.8g}"
    )
    if capture_error != 0.0:
        raise SystemExit("ABORT: GPTQ code extraction did not exactly reproduce a source weight")

    print(f"[3/5] densely packing {recipe} plus selected embedding rows")
    payload, report = pack_model_state(
        model.state_dict(),
        keep["keep_ids"],
        group_size=args.group_size,
        exact_entries=exact_weights,
        recipe_bits=recipe_bits,
        recipe_name=recipe,
    )
    payload["source"] = {
        "gptq_model": str(args.gptq_model),
        "experiment_config": source_config,
        "vocab_corpus": [str(path) for path in args.vocab_corpus],
        "vocab_strategy": args.vocab_strategy,
        "corpus_stats": corpus_stats,
        "keep_set": {key: value for key, value in keep.items() if key != "keep_ids"},
    }
    payload["report"]["source_gptq_linears"] = replaced
    payload["report"]["gptq_code_capture_error"] = capture_error
    payload["report"]["training_token_coverage"] = keep.get("token_coverage")
    payload["report"]["source_gptq_seed"] = int(source_config.get("seed", 0))

    if args.input_vocab_size is not None:
        row_names = [
            name
            for name, entry in payload["state_dict"].items()
            if entry["kind"] in {"quant_rows", "raw_rows"}
        ]
        if len(row_names) != 1:
            raise SystemExit(f"expected one canonical tied embedding tensor, found {row_names}")
        extension = add_input_embedding_extension(
            payload,
            model.state_dict()[row_names[0]].detach().cpu(),
            input_keep["keep_ids"],
            bits=args.input_extension_bits,
            group_size=args.group_size,
        )
        report["tensor_bytes"] = payload["report"]["tensor_bytes"]
        payload["source"]["input_keep_set"] = {
            key: value for key, value in input_keep.items() if key != "keep_ids"
        }
        print(
            f"      asymmetric vocab: output={args.vocab_size:,}, "
            f"input={args.input_vocab_size:,}, extra={extension['extra_rows']:,} rows "
            f"at {args.input_extension_bits} bits; "
            f"extension={payload['report']['input_extension_bytes']:,} bytes"
        )

    if args.embedding_predictor == "token272":
        print("      fitting token-string predictive side information")
        row_names = [
            name
            for name, entry in payload["state_dict"].items()
            if entry["kind"] in {"quant_rows", "raw_rows"}
        ]
        if len(row_names) != 1:
            raise SystemExit(
                "expected one canonical tied embedding tensor, found " + repr(row_names)
            )
        source_weight = model.state_dict()[row_names[0]].detach().cpu()
        predictor, predictor_report = fit_token_predictor(
            source_weight,
            tokenizer,
            sample_size=args.predictor_samples,
            device=args.predictor_device,
        )
        payload["embedding_predictor"] = predictor
        payload["report"]["embedding_predictor"] = predictor_report
        predictor_bytes = state_dict_bytes({"embedding_predictor": predictor["basis"]})
        report["tensor_bytes"] += predictor_bytes
        print(
            f"      predictor={predictor_bytes:,} bytes; "
            f"held-out cosine={predictor_report['heldout_mean_cosine']:.6f}; "
            f"relative RMSE={predictor_report['heldout_relative_rmse']:.6f}"
        )

    print("[4/5] writing the compressed artifact and measuring actual disk bytes")
    final = save_artifact(
        payload,
        args.out,
        lossless_codec=args.lossless_codec,
        zlib_level=args.zlib_level,
    )
    print(
        f"      tensor bytes={report['tensor_bytes']:,}\n"
        f"      file bytes={final['disk_bytes']:,} ({final['disk_bytes'] / 1e9:.6f} GB)\n"
        f"      Bucket B ceiling={ceiling:,}; margin={ceiling - final['disk_bytes']:,} bytes"
    )
    if final["disk_bytes"] >= ceiling:
        raise SystemExit("ABORT: real artifact is outside the requested Bucket B ceiling")

    print("[5/5] validating repack error")
    print(
        f"      max abs={report['max_abs_repack_error']:.8g}; "
        f"max RMSE={report['max_repack_rmse']:.8g}; worst={report['worst_tensor']}"
    )
    if report["max_abs_repack_error"] > 0.02:
        raise SystemExit(
            "ABORT: repacking materially changed the calibrated weights; "
            "do not interpret a downstream accuracy result"
        )
    del model, loaded
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Round 9 artifact ready: {args.out}")


if __name__ == "__main__":
    main()
