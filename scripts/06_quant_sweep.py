#!/usr/bin/env python3
"""Can Gated DeltaNet be quantized? — the experiment that sets our ceiling.

Every published Qwen3.5 quantization refuses to touch `linear_attn`. Qwen's own
official GPTQ-Int4 skips `-:.*attn.*`; RedHat's W4A16 ignore-list contains
`re:.*linear_attn.*`. The consequence is that 2.02 GB — 39% of their "compressed"
checkpoint — is still bf16, and their W4A16 lands at 5.2 GB.

The stated reason is that quantizing linear attention "damages performance during
long-sequence generation" — which is exactly our workload and exactly the thing
accuracy-only benchmarks miss. Nobody has published the measurement for
Qwen3.5-4B, so we take it ourselves, with truncation rate as a first-class metric.

Each config is fake-quantized, saved as a normal bf16 checkpoint, and evaluated
with vLLM at the best-known decoding settings, so what moves is compression
damage rather than decoding damage.

    python scripts/06_quant_sweep.py --configs mlp4 mlp4_lin8 mlp4_lin4
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import gc  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from eaimath import ledger  # noqa: E402
from eaimath.data import REGISTRY, SUITES, load_suite  # noqa: E402
from eaimath.evaluate import run_eval_vllm, save_results, summarize  # noqa: E402
from eaimath.model import DEFAULT_MODEL, load_model, load_tokenizer  # noqa: E402
from eaimath.quantize import apply_recipe, build_recipe, format_size_report  # noqa: E402

# bits per component: (mlp, linear_attn, full_attn, embed)
CONFIGS: dict[str, tuple[int, int, int, int]] = {
    "w16": (16, 16, 16, 16),  # identity — validates the save/eval path
    "mlp4": (4, 16, 16, 16),  # isolate the MLP (54% of params)
    "mlp4_attn4": (4, 16, 4, 16),  # + full attention, still sparing GDN
    "mlp4_lin8": (4, 8, 4, 16),  # GDN at INT8 — the low-risk step
    "mlp4_lin4": (4, 4, 4, 16),  # GDN at INT4 — the question everyone dodges
    "all4": (4, 4, 4, 4),  # + tied embedding, the last 1.27 GB
    "all4_lin8": (4, 8, 4, 4),
    "mlp3_lin8": (3, 8, 4, 4),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--configs", nargs="+", default=["mlp4", "mlp4_lin8", "mlp4_lin4"],
        choices=list(CONFIGS),
    )
    parser.add_argument(
        "--datasets", nargs="+", default=["gate"], choices=sorted(REGISTRY) + sorted(SUITES)
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.10,
        help="Best-known setting; holding it fixed isolates compression damage",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--work-dir", type=Path, default=Path("checkpoints"),
        help="Where quantized checkpoints are written (~8.4 GB each)",
    )
    parser.add_argument(
        "--keep", action="store_true", help="Do not delete checkpoints after eval"
    )
    parser.add_argument("--quant-device", default="cuda:0", help="Device for the quant math")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def build_checkpoint(args, name: str, out_dir: Path) -> dict:
    """Load, fake-quantize, save. Returns the size report."""
    mlp, lin, attn, emb = CONFIGS[name]
    print(f"  [quantize] mlp={mlp}b linear_attn={lin}b full_attn={attn}b embed={emb}b "
          f"g={args.group_size}")

    # CPU-resident model, GPU-resident math: 8.4 GB of weights would otherwise
    # compete with the vLLM engine we start next.
    #
    # multimodal=True keeps the Qwen3_5ForConditionalGeneration wrapper, because
    # vLLM rejects a text-only Qwen3_5TextConfig (vllm#39231). The vision tower
    # rides along on disk but is excluded from quantization and from the score.
    model = load_model(
        args.model, dtype="bfloat16", device_map=None,
        cache_dir=args.cache_dir, multimodal=True,
    )
    recipe = build_recipe(
        mlp_bits=mlp, linear_attn_bits=lin, full_attn_bits=attn,
        embed_bits=emb, group_size=args.group_size,
    )
    report = apply_recipe(model, recipe, device=args.quant_device)
    print(format_size_report(report))

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    load_tokenizer(args.model, cache_dir=args.cache_dir).save_pretrained(out_dir)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return report


def main() -> None:
    args = parse_args()
    examples = load_suite(args.datasets, limit=args.limit, cache_dir=args.cache_dir)
    tokenizer = load_tokenizer(args.model, cache_dir=args.cache_dir)
    suite_tag = "-".join(args.datasets)
    print(f"[sweep] {len(examples)} examples x {len(args.configs)} configs\n")

    results: list[tuple[str, dict, dict]] = []

    for i, name in enumerate(args.configs, 1):
        print(f"{'=' * 66}\n[{i}/{len(args.configs)}] {name}\n{'=' * 66}")
        out_dir = args.work_dir / name
        started = time.time()

        report = build_checkpoint(args, name, out_dir)

        print(f"  [eval] vLLM, repetition_penalty={args.repetition_penalty}")
        predictions, llm = run_eval_vllm(
            str(out_dir),
            tokenizer,
            examples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        # A fresh engine per config is unavoidable: each loads a different
        # checkpoint from disk. Free it before the next one.
        del llm
        gc.collect()
        torch.cuda.empty_cache()

        summary = summarize(predictions)
        run_name = f"quant_{suite_tag}_{name}"
        save_results(
            args.output_dir,
            run_name=run_name,
            config={
                "model": args.model,
                "quant_config": name,
                "bits": dict(zip(("mlp", "linear_attn", "full_attn", "embed"), CONFIGS[name])),
                "group_size": args.group_size,
                "repetition_penalty": args.repetition_penalty,
                "max_new_tokens": args.max_new_tokens,
                "size_report": report,
                "elapsed_seconds": round(time.time() - started, 1),
            },
            predictions=predictions,
        )
        mlp, lin, attn, emb = CONFIGS[name]
        ledger.record(
            name,
            size_gb=report["total_gb"],
            bits_per_weight=report["effective_bits_per_weight"],
            summary=summary,
            notes=f"RTN g{args.group_size}: mlp{mlp} lin{lin} attn{attn} emb{emb}",
            run_name=run_name,
        )
        results.append((name, report, summary))
        print(f"  -> {report['total_gb']:.2f} GB  acc {summary['accuracy']:.3f}  "
              f"trunc {summary['truncation_rate']:.3f}  "
              f"tok {summary['mean_generated_tokens']:.0f}  "
              f"({(time.time() - started) / 60:.1f} min)\n")

        if not args.keep:
            shutil.rmtree(out_dir, ignore_errors=True)

    print(f"\n{'=' * 74}\nQUANTIZATION SWEEP — {suite_tag}, n={len(examples)}\n{'=' * 74}")
    header = f"{'config':<16}{'GB':>8}{'bpw':>7}{'acc':>8}{'trunc':>8}{'mean tok':>10}"
    print(header)
    print("-" * len(header))
    for name, report, summary in results:
        print(
            f"{name:<16}{report['total_gb']:>8.2f}"
            f"{report['effective_bits_per_weight']:>7.2f}{summary['accuracy']:>8.3f}"
            f"{summary['truncation_rate']:>8.3f}{summary['mean_generated_tokens']:>10.0f}"
        )
    print("\nbf16 reference: 8.41 GB, acc 0.950, trunc 0.050, 11128 tokens")
    print("\nledger updated -> RESULTS.md")
    print("paired significance: python scripts/05_compare_runs.py "
          f"--a quant_{suite_tag}_<a> --b quant_{suite_tag}_<b>")


if __name__ == "__main__":
    main()
