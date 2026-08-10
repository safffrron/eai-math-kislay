#!/usr/bin/env python3
"""Print the complete, paste-ready Round 11 evidence block."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROUND = "r11_extensive_a"
ROUND_DIR = Path("experiments/rounds") / ROUND
LOG_DIR = Path("experiments/logs")
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|fallback|ABORT|FAILED", re.IGNORECASE)

CONTROLS = (
    "control_gptq_mlp2",
    "control_gptq_body2",
)
EXTREME = (
    "a_ternary_uniform",
    "a_ternary_protect_attn",
    "a_ternary_mlp_binary_gdn",
    "a_sparse2_protect_attn",
    "a_sparse4_mlp",
    "a_vq1_uniform",
    "a_vq15_uniform",
    "a_vq15_protect_attn",
    "a_vq1_mlp_protect_gdn",
    "a_vq15_sparse_gdn",
)
TIERS = (
    ("screen_n12", "n=12"),
    ("signal_n30", "n=30"),
    ("gate", "n=100"),
    ("checkpoint", "n=560"),
)


def load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def metrics(tag: str, tier: str) -> dict | None:
    payload = load_json(ROUND_DIR / f"{tag}_{tier}_t32768_rp120" / "summary.json")
    return payload["overall"] if payload else None


def build(tag: str) -> dict | None:
    return load_json(ROUND_DIR / f"live-{tag}-build.json")


def print_row(tag: str, tier_label: str, values: dict | None) -> None:
    if values is None:
        print(f"{tag:<34}{tier_label:>8}{'—':>9}{'—':>9}{'—':>9}{'—':>11}{'—':>10}")
        return
    finished = values.get("accuracy_when_finished")
    finished_text = "—" if finished is None else f"{finished:.3f}"
    print(
        f"{tag:<34}{tier_label:>8}{values['accuracy']:>9.3f}"
        f"{values['parse_rate']:>9.3f}{values['truncation_rate']:>9.3f}"
        f"{values['mean_generated_tokens']:>11.0f}{finished_text:>10}"
    )


def print_family(title: str, tags: tuple[str, ...]) -> None:
    print(f"\n{title}")
    header = (
        f"{'candidate':<34}{'tier':>8}{'acc':>9}{'parse':>9}{'trunc':>9}"
        f"{'mean tok':>11}{'acc|fin':>10}"
    )
    print(header)
    print("-" * len(header))
    for tag in tags:
        available = False
        for tier, label in TIERS:
            result = metrics(tag, tier)
            if result is not None:
                print_row(tag, label, result)
                available = True
        if not available:
            print_row(tag, "MISSING", None)
        report = build(tag)
        if report and "total_bytes" in report:
            print(
                f"  representation: {report['total_bytes']:,} bytes / "
                f"{report['effective_bits_per_weight']:.4f} bpw; "
                f"A margin {840_000_000 - report['total_bytes']:,}; "
                f"relative weight error {report['relative_weight_error']:.6f}"
            )
        elif report:
            config = report.get("bits") or report.get("target_bits") or {}
            print(f"  GPTQ cold-start control: {config or 'build metadata archived'}")


def main() -> None:
    print("ROUND 11 EVIDENCE")
    audit = load_json(ROUND_DIR / "live-gsq-source-audit.json")
    if audit:
        print(
            "GSQ source audit: PASS; "
            f"commit {audit['commit'][:12]}; "
            f"binary levels {audit['binary']['levels']}; "
            f"ternary levels {audit['ternary']['levels']}"
        )
    else:
        print("GSQ source audit: MISSING/FAILED (the self-contained matrix still runs)")
    print_family("CALIBRATED 2-BIT COLD-START CONTROLS (not Bucket-A artifacts)", CONTROLS)
    print_family("BUCKET-A REPRESENTATIONS", EXTREME)

    complete = sum(metrics(tag, "screen_n12") is not None for tag in CONTROLS + EXTREME)
    promoted30 = sum(metrics(tag, "signal_n30") is not None for tag in CONTROLS + EXTREME)
    promoted100 = sum(metrics(tag, "gate") is not None for tag in CONTROLS + EXTREME)
    promoted560 = sum(metrics(tag, "checkpoint") is not None for tag in EXTREME)
    print(
        f"\nFUNNEL: {complete}/{len(CONTROLS) + len(EXTREME)} screened; "
        f"{promoted30} reached n=30; {promoted100} reached n=100; "
        f"{promoted560} reached n=560"
    )

    diagnostics: dict[str, str] = {}
    logs = [LOG_DIR / f"{ROUND}_runner.log"]
    for tag in CONTROLS + EXTREME:
        logs.extend(sorted(LOG_DIR.glob(f"{tag}_*_shard*.log")))
    for path in logs:
        if not path.is_file():
            continue
        for line_number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if DIAGNOSTIC.search(line):
                normalized = line.strip()
                diagnostics.setdefault(normalized, f"{path.name}:{line_number}: {line}")
    print("\nDIAGNOSTICS")
    if diagnostics:
        rows = list(diagnostics.values())
        print("\n".join(rows[:100]))
        if len(rows) > 100:
            print(f"... {len(rows) - 100} additional unique diagnostic lines omitted")
    else:
        print("none")


if __name__ == "__main__":
    main()
