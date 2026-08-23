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
config. Safe to leave running for hours; results land in
docs/generated/RESULTS.md as they go,
and a crash costs one config rather than the whole sweep.

    python scripts/06_quant_sweep.py --preset gdn     # ~1.5 h
    python scripts/06_quant_sweep.py --preset full    # ~5-6 h
"""

from __future__ import annotations

import argparse
import json
import re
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
    return module.CONFIGS, module.PRESETS, module.PRESET_ROUND, module.parse_config


CONFIGS, PRESETS, PRESET_ROUND, parse_config = _load_configs()

SCRIPTS = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--configs", nargs="+",
        help="Named configs, or the pattern m<mlp>l<lin>a<attn>e<embed> e.g. m4l8a8e4. "
             "Space- or comma-separated.",
    )
    group.add_argument("--preset", choices=list(PRESETS), default="gdn")
    parser.add_argument(
        "--round", default=None,
        help="Round directory under experiments/rounds/. Defaults to the preset's "
             "declared round. Everything from one round lands together.",
    )
    parser.add_argument(
        "--share-mlp", type=int, default=1,
        help="Tie each group of N MLP blocks (see eaimath/sharing.py). 1 disables.",
    )
    parser.add_argument(
        "--vocab-size", type=int, default=None,
        help="Restrict generation to the N most useful tokens, measuring what a "
             "trimmed vocabulary would cost. Size accounting is unaffected.",
    )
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


def variant_tag(
    group_size: int, repetition_penalty: float,
    share_mlp: int = 1, vocab_size: int | None = None,
) -> str:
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
    if share_mlp > 1:
        parts.append(f"sh{share_mlp}")
    if vocab_size:
        parts.append(f"v{vocab_size // 1024}k")
    return ("_" + "_".join(parts)) if parts else ""


# Lines worth putting on a human's screen. Everything else still goes to the raw
# log -- an overnight sweep produces tens of thousands of lines of vLLM engine
# chatter, and burying three numbers in it is how results get missed.
INTERESTING = re.compile(
    r"^\s*(\[quantize\]|\[sharing\]|\[save\]|\[\d/\d\]|===|---|TOTAL|"
    r"group\s+params|mlp@|linear_attn@|full_attn@|embed@|norm@|other@|"
    r"examples|accuracy|parse rate|TRUNCATION|think-close|mean gen|median gen|"
    r"max gen|acc \||\[math|wall clock|vocabulary|token coverage|embedding saving|"
    r"compression vs|excluded|WARNING|ABORT|Error|error:|Traceback|"
    r"^\s+File \"|ValueError|RuntimeError|TypeError|OutOfMemory|CUDA)"
)


def run(cmd: list[str], raw_log: Path) -> None:
    """Run a subprocess, tee-ing everything to ``raw_log`` and the signal to stdout."""
    raw_log.parent.mkdir(parents=True, exist_ok=True)
    with raw_log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n$ {' '.join(cmd)}\n")
        handle.flush()
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            handle.write(line)
            if INTERESTING.search(line):
                print(line.rstrip(), flush=True)
        process.wait()
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, cmd)


def expand_configs(raw: list[str] | None, preset: str) -> list[str]:
    """Accept `--configs a b c`, `--configs a,b,c`, or a preset name."""
    if not raw:
        return list(PRESETS[preset])
    out: list[str] = []
    for item in raw:
        out.extend(part for part in item.replace(",", " ").split() if part)
    return out


def main() -> None:
    args = parse_args()
    configs = expand_configs(args.configs, args.preset)
    suite_tag = "-".join(args.datasets)
    round_name = args.round or (PRESET_ROUND.get(args.preset, "adhoc")
                                if not args.configs else "adhoc")
    round_dir = args.output_dir / "rounds" / round_name
    log_dir = round_dir / "logs"
    round_dir.mkdir(parents=True, exist_ok=True)

    print(f"[sweep] round {round_name!r} — {len(configs)} configs: {', '.join(configs)}")
    print(f"[sweep] runs -> {round_dir}")
    print(f"[sweep] full logs -> {log_dir}  (console shows results only)\n", flush=True)

    results: list[tuple[str, dict, dict]] = []
    failures: list[tuple[str, str]] = []
    started_all = time.time()

    for i, name in enumerate(configs, 1):
        print(f"{'=' * 68}\n[{i}/{len(configs)}] {name}\n{'=' * 68}", flush=True)
        tag = variant_tag(
            args.group_size, args.repetition_penalty, args.share_mlp, args.vocab_size
        )
        out_dir = args.work_dir / name
        run_name = f"quant_{suite_tag}_{name}{tag}"
        raw_log = log_dir / f"{run_name}.log"
        started = time.time()

        if (round_dir / run_name / "summary.json").exists():
            # Resumable: an overnight sweep that dies at 3 a.m. should not redo
            # the eight hours it already finished.
            print(f"  -- already done, skipping (delete {run_name}/ to redo)\n", flush=True)
            continue

        try:
            run([
                sys.executable, str(SCRIPTS / "07_make_checkpoint.py"),
                "--model", args.model, "--config", name, "--out", str(out_dir),
                "--group-size", str(args.group_size),
                "--quant-device", args.quant_device,
                *(["--share-mlp", str(args.share_mlp)] if args.share_mlp > 1 else []),
                *(["--cache-dir", args.cache_dir] if args.cache_dir else []),
            ], raw_log)
            run([
                sys.executable, str(SCRIPTS / "02_baseline_eval.py"),
                "--backend", "vllm", "--model", str(out_dir),
                "--datasets", *args.datasets,
                "--max-new-tokens", str(args.max_new_tokens),
                "--repetition-penalty", str(args.repetition_penalty),
                "--gpu-memory-utilization", str(args.gpu_memory_utilization),
                "--run-name", run_name, "--output-dir", str(round_dir),
                *(["--limit", str(args.limit)] if args.limit else []),
                *(["--vocab-size", str(args.vocab_size)] if args.vocab_size else []),
                *(["--cache-dir", args.cache_dir] if args.cache_dir else []),
            ], raw_log)
        except subprocess.CalledProcessError as exc:
            # One bad config should not cost a six-hour sweep.
            print(f"  !! {name} FAILED (exit {exc.returncode}) — see {raw_log}\n", flush=True)
            failures.append((name, f"exit {exc.returncode}, log: {raw_log}"))
            shutil.rmtree(out_dir, ignore_errors=True)
            continue

        report = json.loads((out_dir / "size_report.json").read_text())
        summary = json.loads(
            (round_dir / run_name / "summary.json").read_text()
        )["overall"]

        mlp, lin, attn, emb = parse_config(name)
        note = f"RTN g{args.group_size}: mlp{mlp} lin{lin} attn{attn} emb{emb}"
        if args.share_mlp > 1:
            note += f", {args.share_mlp}x MLP sharing (no recovery training)"
        if args.vocab_size:
            note += f", vocab restricted to {args.vocab_size:,}"
        if suite_tag != "gate":
            note += f", {suite_tag} tier"
        # The suite is part of the record's identity: the same recipe scores
        # differently on gate (n=100) and checkpoint (n=560), and sharing one
        # filename would let the second silently overwrite the first.
        record_key = name + tag + ("" if suite_tag == "gate" else f"_{suite_tag}")
        ledger.record(
            record_key,
            size_gb=report["total_gb"],
            bits_per_weight=report["effective_bits_per_weight"],
            summary=summary,
            notes=note,
            run_name=run_name,
            suite=suite_tag,
        )
        results.append((record_key, report, summary))
        print(
            f"  -> {report['total_gb']:.2f} GB  acc {summary['accuracy']:.3f}  "
            f"trunc {summary['truncation_rate']:.3f}  "
            f"tok {summary['mean_generated_tokens']:.0f}  "
            f"({(time.time() - started) / 60:.1f} min)\n", flush=True
        )

        if not args.keep:
            shutil.rmtree(out_dir, ignore_errors=True)

    table = render_table(results, failures, suite_tag)
    print(f"\n{table}")
    write_round_log(round_dir, round_name, args, configs, table, started_all)

    print(
        f"\nledger updated -> docs/generated/RESULTS.md      "
        f"round log -> {round_dir / 'ROUND.md'}"
    )


# bf16 reference, per suite. Printing the gate number under a checkpoint-tier
# table invites exactly the wrong comparison -- 0.905 on 560 problems is not
# "45 points below baseline" when the baseline was measured on a different 100.
BF16_REFERENCE: dict[str, tuple[float, float, float, float, float]] = {
    # Measured at rp=1.20, bf16's actual optimum, and traceable to
    # experiments/rounds/r00_baseline/bf16_recheck_rp120/.
    "gate": (8.41, 16.00, 0.940, 0.060, 10491),
}


def render_table(results, failures, suite: str = "gate") -> str:
    header = f"{'config':<22}{'GB':>8}{'bpw':>7}{'acc':>8}{'trunc':>8}{'mean tok':>10}"
    lines = [
        "=" * 74, f"QUANTIZATION SWEEP — {suite}", "=" * 74, header, "-" * len(header),
    ]
    for name, report, summary in results:
        lines.append(
            f"{name:<22}{report['total_gb']:>8.2f}"
            f"{report['effective_bits_per_weight']:>7.2f}{summary['accuracy']:>8.3f}"
            f"{summary['truncation_rate']:>8.3f}{summary['mean_generated_tokens']:>10.0f}"
        )
    reference = BF16_REFERENCE.get(suite)
    if reference:
        gb, bpw, acc, trunc, tok = reference
        lines.append(
            f"{'bf16 (ref)':<22}{gb:>8.2f}{bpw:>7.2f}{acc:>8.3f}{trunc:>8.3f}{tok:>10.0f}"
        )
    else:
        lines.append(f"{'bf16 (ref)':<22}{'— not measured on this suite —':>43}")
    if failures:
        lines.append("")
        for name, why in failures:
            lines.append(f"FAILED  {name}  ({why})")
    return "\n".join(lines)


def write_round_log(round_dir: Path, round_name: str, args, configs, table, started) -> None:
    """Append this sweep's result to the round's log.

    Appends rather than overwrites: a round is usually several invocations (the
    same preset at three penalties, say), and the first version of this
    truncated the file each time. The overnight run lost four of its five
    per-phase tables that way -- every ROUND.md held only whichever sweep
    happened to finish last.
    """
    path = round_dir / "ROUND.md"
    lines: list[str] = []
    if not path.exists():
        lines += [
            f"# Round `{round_name}`",
            "",
            "One section per sweep. Raw subprocess logs are in `logs/`; per-run",
            "generations and summaries are in the `quant_*` directories beside this file.",
            "",
        ]

    settings = [
        f"suite `{'-'.join(args.datasets)}`"
        f"{f' (limit {args.limit}/set)' if args.limit else ''}",
        f"max_new_tokens {args.max_new_tokens}",
        f"rp {args.repetition_penalty}",
        f"RTN g{args.group_size}",
    ]
    if args.share_mlp > 1:
        settings.append(f"**{args.share_mlp}x MLP sharing, mean init, no recovery training**")
    if args.vocab_size:
        settings.append(f"**vocabulary restricted to {args.vocab_size:,}**")

    lines += [
        f"## {time.strftime('%Y-%m-%d %H:%M')} — {', '.join(configs)}",
        "",
        f"- {' · '.join(settings)}",
        f"- took {(time.time() - started) / 3600:.1f} h",
        "",
        "```",
        table,
        "```",
        "",
    ]
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


if __name__ == "__main__":
    main()
