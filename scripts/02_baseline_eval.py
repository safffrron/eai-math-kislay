#!/usr/bin/env python3
"""Baseline BF16 math eval — establishes the accuracy AND token-budget reference.

This is the most important number in the project. Every compression recipe is
scored as a delta against it, and the truncation rate it reports decides our
strategy: if BF16 already truncates on hard problems, token efficiency matters
more than bits and the priority order changes.

Start with:
    python scripts/02_baseline_eval.py --datasets math500 --limit 25 --max-new-tokens 8192
"""

from __future__ import annotations

import os

# Must be set before torch initializes CUDA. DynamicCache grows by torch.cat on
# every decode step, so without expandable segments the allocator fragments and
# peaks at ~2x the KV cache -- which is what OOMs a long-CoT run.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from eaimath.data import REGISTRY, SUITES, load_examples_file, load_suite  # noqa: E402
from eaimath.evaluate import (  # noqa: E402
    format_summary,
    run_eval,
    run_eval_vllm,
    save_results,
)
from eaimath.model import (  # noqa: E402
    DEFAULT_MODEL,
    estimate_memory,
    free_vram_gb,
    load_model,
    load_tokenizer,
    strip_unused_modules,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["gate"],
        choices=sorted(REGISTRY) + sorted(SUITES),
        help="Benchmarks or a tier name (gate/checkpoint/holdout). --limit applies per dataset.",
    )
    parser.add_argument(
        "--examples-file",
        type=Path,
        default=None,
        help="Immutable JSONL evaluation snapshot. When supplied, --datasets is "
        "recorded only as a label and no Hub dataset is opened.",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Cap examples per dataset (default: all)"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=65536,
        help="Submission default: 65536 tokens. Override it explicitly for "
        "controlled truncation sweeps (for example, 32768 or 4096).",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="HF backend only")
    parser.add_argument(
        "--backend",
        default="hf",
        choices=["hf", "vllm", "gptqmodel"],
        help="vllm uses continuous batching for dense checkpoints. gptqmodel loads "
        "packed mixed-precision GPTQ diagnostics through its native runtime.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="vLLM backend only; lower it when sharing a GPU",
    )
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="HF-portable anti-repetition. 1.10 measured best; 1.0 disables. "
        "Worth ~+33 accuracy points on this model -- see README.",
    )
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0, help="Generation seed")
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=None,
                        help="Explicit chat-template thinking mode; omitted preserves the template default.")
    parser.add_argument("--record-token-ids", action="store_true",
                        help="Save exact vLLM prompt/completion IDs, including stop tokens, for trajectory replay.")
    parser.add_argument(
        "--vllm-enforce-eager", action="store_true",
        help="Disable CUDA-graph compilation in vLLM for a controlled determinism audit.",
    )
    parser.add_argument(
        "--vllm-max-num-seqs", type=int, default=None,
        help="Cap concurrently scheduled vLLM requests; 1 isolates batch-schedule effects.",
    )
    parser.add_argument(
        "--stop-token-id",
        type=int,
        action="append",
        default=None,
        help="Explicit vLLM stop token id; repeat for multiple ids. The reset "
        "audit uses Qwen's <|im_end|> and <|endoftext|> ids.",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=0.0,
        help="Qwen recommends 1.5 for thinking mode; it is an anti-repetition "
        "measure and directly targets our truncation problem. vLLM backend only.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0.0 = greedy. Qwen recommends 1.0 for thinking mode; greedy is a "
        "known repetition trigger, so compare both.",
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    parser.add_argument(
        "--round",
        default=None,
        help="File this run under experiments/rounds/<round>/, the same way "
        "06_quant_sweep.py does. Without it the run lands in --output-dir "
        "directly, which is how experiments/ became a flat pile.",
    )
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Pin the model to one GPU. The model is 8.4 GB, so sharding it "
        "across GPUs only adds cross-device hops; use --num-shards for parallelism.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Split examples across N processes for data-parallel eval",
    )
    parser.add_argument(
        "--shard-index", type=int, default=0, help="Which shard this process runs (0-based)"
    )
    parser.add_argument(
        "--keep-vision",
        action="store_true",
        help="Keep the vision tower and MTP head (default strips them)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Run even when the VRAM preflight predicts OOM",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Restrict generation to the N most useful tokens (vLLM only). "
        "Measures what trimming the vocabulary would cost in accuracy, without "
        "rebuilding the tokenizer -- see eaimath/vocab.py.",
    )
    parser.add_argument(
        "--vocab-corpus",
        type=Path,
        nargs="+",
        default=None,
        help="Training-trace JSONL files used to rank a restricted vocabulary. "
        "Records may contain `completion` (preferred) or `response`. If omitted, "
        "previous experiment generations are used for backward compatibility.",
    )
    parser.add_argument(
        "--vocab-keep-file",
        type=Path,
        default=None,
        help="JSON list of exact original token ids stored by a physical artifact. "
        "Unlike --vocab-size this does not rank a new set using evaluation prompts.",
    )
    parser.add_argument(
        "--record-as",
        default=None,
        help="Write a ledger record under this name. Only 06_quant_sweep.py did "
        "this before, so a baseline measured here never reached RESULTS.md and "
        "the bf16 row drifted away from any run that produced it.",
    )
    parser.add_argument(
        "--record-size-gb",
        type=float,
        default=None,
        help="Size for the ledger record. Defaults to the uncompressed model, "
        "which is what --record-as is normally used for.",
    )
    return parser.parse_args()


def build_vocab_mask(tokenizer, target_size: int, examples, cache_dir, corpus_paths=None):
    """Token ids to keep, ranked over prompts + our own generated traces.

    Frequencies come from the model's actual output, not a generic corpus: what
    matters is the tokens a math CoT emits, and we have thousands of those on
    disk from previous runs.
    """
    from eaimath.vocab import build_keep_set, embedding_savings, token_frequencies

    corpus = [ex.problem for ex in examples] + [ex.answer for ex in examples]
    traces = (
        [Path(path) for path in corpus_paths]
        if corpus_paths
        else sorted(Path("experiments").rglob("generations.jsonl"))[:20]
    )
    kept_traces = 0
    trace_chars = 0
    for path in traces:
        if not path.is_file():
            raise SystemExit(f"ABORT: vocabulary corpus does not exist: {path}")
        with path.open() as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # The field is `response` -- see evaluate.MathPrediction. Reading
                # a key that does not exist here is what made the first probe
                # measure a 4k vocabulary of problem-statement tokens instead of
                # the CoT vocabulary it was supposed to measure.
                text = row.get("completion") or row.get("response") or ""
                if text:
                    corpus.append(text)
                    kept_traces += 1
                    trace_chars += len(text)

    if trace_chars < 1_000_000:
        raise SystemExit(
            f"ABORT: only {trace_chars:,} characters of generated traces found "
            f"across {len(traces)} trace files.\n"
            "  The keep-set must be ranked over chain-of-thought text, not problem\n"
            "  statements -- a vocabulary chosen from problems cannot express the\n"
            "  reasoning and the probe measures nothing.\n"
            "  -> run any eval without --vocab-size first to produce traces."
        )

    counts = token_frequencies(corpus, tokenizer)
    keep = build_keep_set(counts, tokenizer, target_size)
    saving = embedding_savings(
        keep["original_vocab"], keep["kept"], hidden_size=2560, bits_per_weight=4.125
    )
    print(
        f"      vocabulary: {keep['original_vocab']:,} -> {keep['kept']:,} "
        f"(from {kept_traces} traces / {trace_chars / 1e6:.1f} M chars, "
        f"{keep['observed_distinct']:,} distinct tokens observed)\n"
        f"      token coverage {keep.get('token_coverage', 0):.4f}  "
        f"(mass lost {keep.get('dropped_token_mass', 0):.4f})\n"
        f"      embedding saving at 4.125 bpw: {saving['saved_mb']:.0f} MB"
    )
    if keep["filled_by_id_order"]:
        print(
            f"      NOTE: {keep['filled_by_id_order']:,} slots filled by token-id "
            "order — the corpus had fewer distinct tokens than the budget"
        )
    return keep["keep_ids"]


def main() -> None:
    args = parse_args()
    if args.stop_token_id and args.backend != "vllm":
        raise SystemExit("--stop-token-id currently requires --backend vllm")
    if args.record_token_ids and args.backend != "vllm":
        raise SystemExit("--record-token-ids currently requires --backend vllm")
    if args.vllm_max_num_seqs is not None and args.vllm_max_num_seqs < 1:
        raise SystemExit("--vllm-max-num-seqs must be positive")
    limit_tag = f"_n{args.limit}" if args.limit else ""
    run_name = args.run_name or (
        f"baseline_bf16_{'-'.join(args.datasets)}{limit_tag}_t{args.max_new_tokens}"
    )
    if args.num_shards > 1:
        run_name = f"{run_name}_shard{args.shard_index}of{args.num_shards}"

    print(f"[1/4] loading datasets: {args.datasets} (limit {args.limit} each)")
    if args.examples_file:
        examples = load_examples_file(args.examples_file, limit=args.limit)
    else:
        examples = load_suite(args.datasets, limit=args.limit, cache_dir=args.cache_dir)
    if args.num_shards > 1:
        # Stride-slice rather than block-split so every shard gets a comparable
        # mix of problem difficulty (these sets are ordered by level).
        examples = examples[args.shard_index :: args.num_shards]
    print(f"      {len(examples)} examples")

    print(f"[2/4] loading {args.model} on {args.device} (backend={args.backend})")
    tokenizer = load_tokenizer(args.model, cache_dir=args.cache_dir)
    model = None
    if args.backend == "hf":
        model = load_model(
            args.model, dtype="bfloat16", device=args.device, cache_dir=args.cache_dir
        )
    elif args.backend == "gptqmodel":
        from eaimath.gptq_backend import load_gptq_for_generation

        model = load_gptq_for_generation(args.model, args.device)

    if args.backend == "hf":
        if not args.keep_vision:
            report = strip_unused_modules(model)
            if report["already_text_only"]:
                print("      text-only checkpoint; vision+MTP never allocated")
            else:
                print(
                    f"      stripped {report['num_params_removed']:,} params "
                    f"({report['bytes_removed_bf16'] / 1e9:.3f} GB bf16)"
                )

        estimate = estimate_memory(model, args.batch_size, args.max_new_tokens)
        free_gb, total_gb = free_vram_gb(model.device)
        print(
            f"      memory: weights {estimate['weights_gb']:.1f} + KV "
            f"{estimate['kv_cache_gb']:.1f} (peak {estimate['kv_peak_gb']:.1f}, "
            f"x{estimate['growth_factor']:.1f} for cache regrowth) + state "
            f"{estimate['ssm_state_gb']:.1f} = {estimate['total_gb']:.1f} GB peak; "
            f"{free_gb:.1f}/{total_gb:.1f} GB free"
        )
        if estimate["total_gb"] > free_gb * 0.9:
            safe_batch = int(
                (free_gb * 0.8 - estimate["weights_gb"] - estimate["ssm_state_gb"])
                * 1e9
                / (estimate["kv_bytes_per_token"] * args.max_new_tokens * estimate["growth_factor"])
            )
            message = (
                f"Not enough free VRAM on {model.device}: need "
                f"~{estimate['total_gb']:.1f} GB at batch {args.batch_size}, only "
                f"{free_gb:.1f} GB free (another job is probably using this GPU).\n"
                f"  -> pick an idle GPU (python scripts/00_env_check.py), or "
                + (
                    f"use --batch-size {safe_batch}"
                    if safe_batch >= 1
                    else "lower --max-new-tokens"
                )
                + "\n  -> or pass --force to try anyway (batch auto-halves on OOM)."
            )
            if not args.force:
                raise SystemExit(f"\nABORT: {message}")
            print(f"      WARNING: {message}")
    elif args.backend == "gptqmodel":
        print(
            "      packed GPTQModel checkpoint; using native quantized generation "
            "without the dense-HF memory preflight"
        )

    print(
        f"[3/4] generating (max_new_tokens={args.max_new_tokens}, "
        f"temperature={args.temperature}, repetition_penalty={args.repetition_penalty}, "
        f"batch={args.batch_size}, backend={args.backend})"
    )
    allowed_token_ids = None
    if args.vocab_size and args.vocab_keep_file:
        raise SystemExit("use either --vocab-size or --vocab-keep-file, not both")
    if args.vocab_size or args.vocab_keep_file:
        if args.backend != "vllm":
            raise SystemExit("vocabulary restriction requires --backend vllm")
        if args.vocab_keep_file:
            if not args.vocab_keep_file.is_file():
                raise SystemExit(f"vocabulary keep file does not exist: {args.vocab_keep_file}")
            allowed_token_ids = [int(value) for value in json.loads(args.vocab_keep_file.read_text())]
            if not allowed_token_ids or len(allowed_token_ids) != len(set(allowed_token_ids)):
                raise SystemExit("--vocab-keep-file must contain a non-empty unique JSON id list")
            print(
                f"      vocabulary: using {len(allowed_token_ids):,} fixed original ids "
                f"from {args.vocab_keep_file}"
            )
        else:
            allowed_token_ids = build_vocab_mask(
                tokenizer,
                args.vocab_size,
                examples,
                args.cache_dir,
                args.vocab_corpus,
            )

    started = time.time()
    if args.backend == "vllm":
        predictions, _ = run_eval_vllm(
            args.model,
            tokenizer,
            examples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=args.presence_penalty,
            repetition_penalty=args.repetition_penalty,
            gpu_memory_utilization=args.gpu_memory_utilization,
            allowed_token_ids=allowed_token_ids,
            stop_token_ids=args.stop_token_id,
            seed=args.seed,
            enforce_eager=args.vllm_enforce_eager,
            max_num_seqs=args.vllm_max_num_seqs,
            record_token_ids=args.record_token_ids,
            enable_thinking=args.enable_thinking,
        )
    else:
        predictions = run_eval(
            model,
            tokenizer,
            examples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            batch_size=args.batch_size,
            enable_thinking=args.enable_thinking,
        )
    elapsed = time.time() - started

    config = {
        "model": args.model,
        "datasets": args.datasets,
        "limit": args.limit,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "batch_size": args.batch_size,
        "backend": args.backend,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": args.seed,
        "enable_thinking": args.enable_thinking,
        "record_token_ids": args.record_token_ids,
        "vllm_enforce_eager": args.vllm_enforce_eager,
        "vllm_max_num_seqs": args.vllm_max_num_seqs,
        "stop_token_ids": sorted(set(args.stop_token_id or [])) or None,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "vocab_size": args.vocab_size,
        "vocab_corpus": ([str(path) for path in args.vocab_corpus] if args.vocab_corpus else None),
        "vocab_keep_file": str(args.vocab_keep_file) if args.vocab_keep_file else None,
        "examples_file": str(args.examples_file) if args.examples_file else None,
        "examples_sha256": (
            hashlib.sha256(args.examples_file.read_bytes()).hexdigest()
            if args.examples_file
            else None
        ),
        "stripped_vision_mtp": args.backend == "hf" and not args.keep_vision,
        "device": args.device,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "elapsed_seconds": round(elapsed, 1),
    }

    print("[4/4] scoring")
    output_dir = args.output_dir / "rounds" / args.round if args.round else args.output_dir
    out_dir = save_results(output_dir, run_name=run_name, config=config, predictions=predictions)
    summary = json.loads((out_dir / "summary.json").read_text())

    print(f"\n=== {run_name} ===")
    print(format_summary(summary))
    print(f"\n  wall clock          {elapsed / 60:.1f} min")
    print(f"\nwrote {out_dir}/summary.json")

    if args.record_as:
        from eaimath import buckets, ledger

        suite = "-".join(args.datasets)
        ledger.record(
            args.record_as,
            size_gb=args.record_size_gb or buckets.ORIGINAL_GB,
            bits_per_weight=16.0 if args.record_size_gb is None else 0.0,
            summary=summary["overall"],
            notes=f"bf16 reference, greedy, repetition_penalty={args.repetition_penalty}",
            run_name=run_name,
            suite=suite if suite in ("gate", "checkpoint", "holdout") else "gate",
        )
        print(f"recorded as {args.record_as!r} — rebuild with scripts/results.py")

    if summary["overall"]["truncation_rate"] > 0.2:
        print(
            "\n!! truncation rate > 20% at BF16. Token efficiency is the bottleneck, "
            "not bits — raise --max-new-tokens and re-run before trusting any accuracy number."
        )


if __name__ == "__main__":
    main()
