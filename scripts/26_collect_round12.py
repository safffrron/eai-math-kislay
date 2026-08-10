#!/usr/bin/env python3
"""Print Round-12 evidence and optionally remove every non-winning checkpoint."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

ROUND = "r12_learned_cross_band"
ROUND_DIR = Path("experiments/rounds") / ROUND
CHECKPOINTS = Path("checkpoints")
BRANCHES = ("short2500", "balanced6000")
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|fallback|ABORT|FAILED", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prune-checkpoints",
        action="store_true",
        help="Delete only named reproducible r12 intermediates, retaining a B/C "
        "candidate only when it beats the established checkpoint score.",
    )
    return parser.parse_args()


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def summary(run: str) -> dict | None:
    payload = load(ROUND_DIR / run / "summary.json")
    return payload["overall"] if payload else None


def deepest(tag: str) -> tuple[str, dict] | None:
    for suffix, label in (
        ("checkpoint_t32768_rp120", "n=560"),
        ("gate_t32768_rp120", "n=100"),
        ("signal_n30_t32768_rp120", "n=30"),
        ("screen_n12_t32768_rp120", "n=12"),
    ):
        metrics = summary(f"{tag}_{suffix}")
        if metrics:
            return label, metrics
    return None


def score_key(result: tuple[str, dict]) -> tuple:
    tier, metrics = result
    depth = {"n=12": 1, "n=30": 2, "n=100": 3, "n=560": 4}[tier]
    return (
        depth,
        metrics["accuracy"],
        metrics["parse_rate"],
        -metrics["truncation_rate"],
    )


def print_row(tag: str, result: tuple[str, dict] | None) -> None:
    if not result:
        print(f"{tag:<48}{'MISSING':>49}")
        return
    tier, metrics = result
    finished = metrics.get("accuracy_when_finished")
    finished_text = "—" if finished is None else f"{finished:.3f}"
    print(
        f"{tag:<48}{tier:>7}{metrics['num_examples']:>6}"
        f"{metrics['accuracy']:>8.3f}{metrics['parse_rate']:>8.3f}"
        f"{metrics['truncation_rate']:>8.3f}"
        f"{metrics['mean_generated_tokens']:>11.0f}{finished_text:>10}"
    )


def candidates(kind: str) -> list[tuple[str, tuple[str, dict]]]:
    rows = []
    for branch in BRANCHES:
        tag = f"{branch}_{kind}"
        result = deepest(tag)
        if result:
            rows.append((branch, result))
    return rows


def retained_a_adapter() -> str | None:
    rows = []
    suffix = "_recovery_checkpoint_t32768_rp120"
    for path in ROUND_DIR.glob(f"*_a_*{suffix}"):
        tag = path.name.removesuffix("_checkpoint_t32768_rp120")
        result = deepest(tag)
        if not result or result[0] != "n=560" or result[1]["accuracy"] < 0.20:
            continue
        branch = next((item for item in BRANCHES if tag.startswith(f"{item}_a_")), None)
        if branch is None:
            continue
        preset = tag.removeprefix(f"{branch}_a_").removesuffix("_recovery")
        rows.append((score_key(result), f"r12_{branch}_a_{preset}_adapter"))
    return max(rows)[1] if rows else None


def retained_winners() -> tuple[str | None, str | None, str | None]:
    # The previous n=560 anchors are B=.787 and C=.905. Expanded checkpoints
    # are valuable only if Round 12 clears those anchors on the same suite.
    b_rows = []
    for kind in ("b_m3l3a8e8_v30", "b_m3l3a8e8_v30_token"):
        b_rows.extend(row for row in candidates(kind) if row[1][0] == "n=560")
    c_rows = []
    for kind in ("c_m5l6a8e4", "gauge_c_m5l6a8e4"):
        c_rows.extend(row for row in candidates(kind) if row[1][0] == "n=560")
    best_b = max(b_rows, key=lambda row: score_key(row[1])) if b_rows else None
    best_c = max(c_rows, key=lambda row: score_key(row[1])) if c_rows else None
    keep_b = best_b[0] if best_b and best_b[1][1]["accuracy"] >= 0.790 else None
    keep_c = best_c[0] if best_c and best_c[1][1]["accuracy"] > 0.905 else None
    return keep_b, keep_c, retained_a_adapter()


def path_bytes(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        return path.lstat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def prune() -> None:
    failed = sorted(ROUND_DIR.glob("live-*-failed.json"))
    if failed:
        print(
            "checkpoint pruning skipped: resumable branch failure marker(s): "
            + ", ".join(path.name for path in failed)
        )
        return
    keep_b, keep_c, keep_a = retained_winners()
    known: set[str] = set()
    for branch in BRANCHES:
        known.update(
            {
                f"r12_train_{branch}",
                f"r12_{branch}_c_m5l6a8e4",
                f"r12_{branch}_b_source_a8e8",
                f"r12_{branch}_b_gptq_m3l3a8e8",
                f"r12_{branch}_b_zero_hf",
                f"r12_{branch}_b_token_hf",
                f"r12_{branch}_b_v30000.pt",
                f"r12_{branch}_b_v30000.pt.json",
                f"r12_{branch}_b_v30000.pt.keep_ids.json",
                f"r12_{branch}_gauge_source",
                f"r12_{branch}_gauge_c_m5l6a8e4",
            }
        )
    known.update(path.name for path in CHECKPOINTS.glob("r12_*_a_*"))

    keep = set()
    if keep_b:
        keep.update(
            {
                f"r12_{keep_b}_b_v30000.pt",
                f"r12_{keep_b}_b_v30000.pt.json",
                f"r12_{keep_b}_b_v30000.pt.keep_ids.json",
            }
        )
    if keep_c:
        ordinary = deepest(f"{keep_c}_c_m5l6a8e4")
        gauge = deepest(f"{keep_c}_gauge_c_m5l6a8e4")
        suffix = (
            "gauge_c_m5l6a8e4"
            if gauge and (not ordinary or score_key(gauge) > score_key(ordinary))
            else "c_m5l6a8e4"
        )
        keep.add(f"r12_{keep_c}_{suffix}")
    if keep_a:
        keep.update({keep_a, keep_a.removesuffix("_adapter")})

    deleted_bytes = 0
    deleted = []
    if CHECKPOINTS.is_dir():
        for path in sorted(CHECKPOINTS.iterdir()):
            if path.name in known and path.name not in keep:
                deleted_bytes += path_bytes(path)
                deleted.append(str(path))
                remove(path)
    report = {
        "retained_b_branch": keep_b,
        "retained_c_branch": keep_c,
        "retained_a_adapter": keep_a,
        "retained_paths": sorted(keep),
        "deleted_paths": deleted,
        "deleted_bytes": deleted_bytes,
        "policy": (
            "retain only same-suite improvements over B=.787 and C=.905, plus the "
            "best byte-accounted A recovery adapter reaching n=560 at accuracy >=.20"
        ),
    }
    (ROUND_DIR / "live-prune-report.json").write_text(json.dumps(report, indent=2))
    print(
        f"checkpoint pruning: deleted {len(deleted)} paths / {deleted_bytes / 1e9:.3f} GB; "
        f"retained A={keep_a or 'none'}, B={keep_b or 'none'}, C={keep_c or 'none'}"
    )


def main() -> None:
    args = parse_args()
    print("ROUND 12 EVIDENCE")
    selection = load(ROUND_DIR / "live-a-selection.json")
    if selection:
        print(
            f"A selection: {selection.get('selection_source')}; "
            f"{', '.join(selection.get('selected', []))}"
        )
    else:
        print("A selection: MISSING")

    header = (
        f"{'candidate':<48}{'tier':>7}{'n':>6}{'acc':>8}{'parse':>8}"
        f"{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}"
    )
    print("\nCONTROLS AND B/C CANDIDATES")
    print(header)
    print("-" * len(header))
    print_row("paro_int4", deepest("paro_int4"))
    print_row("hadamard_c_m5l6a8e4", deepest("hadamard_c_m5l6a8e4"))
    for branch in BRANCHES:
        bf16 = summary(f"{branch}_bf16_signal_n30_t32768_rp120")
        print_row(f"{branch}_bf16", ("n=30", bf16) if bf16 else None)
        print_row(f"{branch}_c_m5l6a8e4", deepest(f"{branch}_c_m5l6a8e4"))
        print_row(
            f"{branch}_gauge_c_m5l6a8e4",
            deepest(f"{branch}_gauge_c_m5l6a8e4"),
        )
        print_row(f"{branch}_b_m3l3a8e8_v30", deepest(f"{branch}_b_m3l3a8e8_v30"))
        print_row(
            f"{branch}_b_m3l3a8e8_v30_token",
            deepest(f"{branch}_b_m3l3a8e8_v30_token"),
        )
        artifact = load(ROUND_DIR / f"live-{branch}-b-artifact.json")
        predictor = (artifact or {}).get("embedding_predictor")
        if predictor:
            print(
                f"  {branch} token predictor: {predictor['stored_bytes']:,} bytes; "
                f"held-out cosine {predictor['heldout_mean_cosine']:.6f}; "
                f"relative RMSE {predictor['heldout_relative_rmse']:.6f}"
            )
        entropy = load(ROUND_DIR / f"live-{branch}-b-entropy.json")
        if entropy:
            print(
                f"  {branch} entropy: exact zlib savings "
                f"{entropy['zlib_savings_bytes']:,} bytes; zero-order headroom "
                f"{entropy['zero_order_headroom_bytes']:,} bytes"
            )

    print("\nBUCKET-A LEARNED-PRIOR CANDIDATES")
    print(header)
    print("-" * len(header))
    a_tags = set()
    for path in ROUND_DIR.glob("*_a_*_screen_n12_t32768_rp120"):
        a_tags.add(path.name.removesuffix("_screen_n12_t32768_rp120"))
    for tag in sorted(a_tags):
        print_row(tag, deepest(tag))
        report = load(ROUND_DIR / f"live-{tag.replace('_a_', '-a-', 1)}-build.json")
        if report:
            if report.get("representation_total_bytes") is not None:
                print(
                    f"  representation: {report['representation_total_bytes']:,} bytes; "
                    f"base {report['base_representation_bytes']:,}; "
                    f"adapter {report['adapter_disk_bytes']:,}; "
                    f"rank {report['lora_rank']} {report['target_profile']}"
                )
            else:
                print(
                    f"  representation: {report['total_bytes']:,} bytes / "
                    f"{report['effective_bits_per_weight']:.4f} bpw; "
                    f"relative weight error {report['relative_weight_error']:.6f}"
                )

    diagnostics: dict[str, str] = {}
    logs = [Path("experiments/logs") / f"{ROUND}_runner.log"]
    logs.extend(sorted(Path("experiments/logs").glob("*r12*_shard*.log")))
    logs.extend(sorted(Path("experiments/logs").glob("short2500*_shard*.log")))
    logs.extend(sorted(Path("experiments/logs").glob("balanced6000*_shard*.log")))
    logs.extend(sorted(Path("experiments/logs").glob("paro_int4*_shard*.log")))
    for path in logs:
        if not path.is_file():
            continue
        for line_number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if DIAGNOSTIC.search(line):
                diagnostics.setdefault(line.strip(), f"{path.name}:{line_number}: {line}")
    print("\nDIAGNOSTICS")
    values = list(diagnostics.values())
    print("\n".join(values[:80]) if values else "none")
    if len(values) > 80:
        print(f"... {len(values) - 80} additional unique diagnostic lines omitted")

    if args.prune_checkpoints:
        print("")
        prune()


if __name__ == "__main__":
    main()
