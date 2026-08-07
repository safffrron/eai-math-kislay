#!/usr/bin/env python3
"""Can Gated DeltaNet be quantized? — the experiment that sets our ceiling.

Every published Qwen3.5 quantization refuses to touch `linear_attn`. Qwen's own
official GPTQ-Int4 skips `-:.*attn.*`; RedHat's W4A16 ignore-list contains
`re:.*linear_attn.*`. The consequence is that 2.02 GB — 39% of their "compressed"
checkpoint — stays bf16, and their W4A16 lands at 5.2 GB.

The stated reason is that quantizing linear attention "damages performance during
long-sequence generation", which is exactly our workload and exactly what
accuracy-only benchmarks miss. Nobody has published the measurement for
Qwen3.5-4B, so we take it, with truncation rate as a first-class metric.

Each config runs as two subprocesses — build, then evaluate — so every vLLM
engine is torn down with its process and cannot strand GPU memory for the next
config. Safe to leave running for hours; results land in RESULTS.md as they go,
and a crash costs one config rather than the whole sweep.

    python scripts/06_quant_sweep.py --preset gdn     # ~1.5 h
    python scripts/06_quant_sweep.py --preset full    # ~5-6 h
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eaimath import ledger  # noqa: E402
from eaimath.data import REGISTRY, SUITES  # noqa: E402
from eaimath.model import DEFAULT_MODEL  # noqa: E402

# The config table lives with the builder; import it by path rather than
# duplicating it, since the two must never disagree.
def _load_configs():
    import importlib.util

    path = Path(__file__).resolve().parent / "07_make_checkpoint.py"
    spec = importlib.util.spec_from_file_location("make_checkpoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CONFIGS, module.PRESETS, module.parse_config


CONFIGS, PRESETS, parse_config = _load_configs()

SCRIPTS = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--configs", nargs="+",
        help="Named configs, or the pattern m<mlp>l<lin>a<attn>e<embed> e.g. m4l8a8e4",
    )
    group.add_argument("--preset", choices=list(PRESETS), default="gdn")
    parser.add_argument(
        "--datasets", nargs="+", default=["gate"], choices=sorted(REGISTRY) + sorted(SUITES)
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument(
        "--repetition-penalty", type=float, default=1.10,
        help="Held fixed at the best-known value so what moves is compression damage",
    )
    parser.add_argument("--work-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--keep", action="store_true", help="Keep checkpoints after eval")
    parser.add_argument("--quant-device", default="cuda:0")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def variant_tag(group_size: int, repetition_penalty: float) -> str:
    """Suffix distinguishing runs of the same bit-config under different settings.

    Without this, re-running a config at a different group size or penalty
    silently overwrites the earlier result -- both its summary.json and its
    ledger row. Defaults are unsuffixed so existing names stay stable.
    """
    parts = []
    if group_size != 128:
        parts.append(f"g{group_size}")
    if abs(repetition_penalty - 1.10) > 1e-9:
        parts.append(f"rp{repetition_penalty:g}".replace(".", ""))
    return ("_" + "_".join(parts)) if parts else ""


def run(cmd: list[str]) -> None:
    print(f"  $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    configs = args.configs or PRESETS[args.preset]
    suite_tag = "-".join(args.datasets)
    print(f"[sweep] {len(configs)} configs: {', '.join(configs)}\n")

    results: list[tuple[str, dict, dict]] = []
    failures: list[tuple[str, str]] = []

    for i, name in enumerate(configs, 1):
        print(f"{'=' * 68}\n[{i}/{len(configs)}] {name}\n{'=' * 68}", flush=True)
        tag = variant_tag(args.group_size, args.repetition_penalty)
        out_dir = args.work_dir / name
        run_name = f"quant_{suite_tag}_{name}{tag}"
        started = time.time()

        try:
            run([
                sys.executable, str(SCRIPTS / "07_make_checkpoint.py"),
                "--model", args.model, "--config", name, "--out", str(out_dir),
                "--group-size", str(args.group_size),
                "--quant-device", args.quant_device,
                *(["--cache-dir", args.cache_dir] if args.cache_dir else []),
            ])
            run([
                sys.executable, str(SCRIPTS / "02_baseline_eval.py"),
                "--backend", "vllm", "--model", str(out_dir),
                "--datasets", *args.datasets,
                "--max-new-tokens", str(args.max_new_tokens),
                "--repetition-penalty", str(args.repetition_penalty),
                "--gpu-memory-utilization", str(args.gpu_memory_utilization),
                "--run-name", run_name, "--output-dir", str(args.output_dir),
                *(["--limit", str(args.limit)] if args.limit else []),
                *(["--cache-dir", args.cache_dir] if args.cache_dir else []),
            ])
        except subprocess.CalledProcessError as exc:
            # One bad config should not cost a six-hour sweep.
            print(f"  !! {name} FAILED ({exc}); continuing\n", flush=True)
            failures.append((name, str(exc)))
            shutil.rmtree(out_dir, ignore_errors=True)
            continue

        report = json.loads((out_dir / "size_report.json").read_text())
        summary = json.loads(
            (args.output_dir / run_name / "summary.json").read_text()
        )["overall"]

        mlp, lin, attn, emb = parse_config(name)
        ledger.record(
            name + tag,
            size_gb=report["total_gb"],
            bits_per_weight=report["effective_bits_per_weight"],
            summary=summary,
            notes=f"RTN g{args.group_size}: mlp{mlp} lin{lin} attn{attn} emb{emb}",
            run_name=run_name,
        )
        results.append((name, report, summary))
        print(
            f"  -> {report['total_gb']:.2f} GB  acc {summary['accuracy']:.3f}  "
            f"trunc {summary['truncation_rate']:.3f}  "
            f"tok {summary['mean_generated_tokens']:.0f}  "
            f"({(time.time() - started) / 60:.1f} min)\n", flush=True
        )

        if not args.keep:
            shutil.rmtree(out_dir, ignore_errors=True)

    print(f"\n{'=' * 74}\nQUANTIZATION SWEEP — {suite_tag}\n{'=' * 74}")
    header = f"{'config':<16}{'GB':>8}{'bpw':>7}{'acc':>8}{'trunc':>8}{'mean tok':>10}"
    print(header)
    print("-" * len(header))
    for name, report, summary in results:
        print(
            f"{name:<16}{report['total_gb']:>8.2f}"
            f"{report['effective_bits_per_weight']:>7.2f}{summary['accuracy']:>8.3f}"
            f"{summary['truncation_rate']:>8.3f}{summary['mean_generated_tokens']:>10.0f}"
        )
    print(f"{'bf16 (ref)':<16}{8.41:>8.2f}{16.00:>7.2f}{0.950:>8.3f}{0.050:>8.3f}{11128:>10.0f}")

    if failures:
        print(f"\nFAILED: {', '.join(n for n, _ in failures)}")
    print("\nledger updated -> RESULTS.md")
    print(
        "paired significance:\n"
        f"  python scripts/05_compare_runs.py --a quant_{suite_tag}_mlp4 "
        f"--b quant_{suite_tag}_mlp4_lin4"
    )


if __name__ == "__main__":
    main()
