#!/usr/bin/env python3
"""Print the paste-ready evidence block for Round 17."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files

ROUND = "r17_fisher_physical"
ROOT = Path("experiments/rounds") / ROUND
R16 = Path("experiments/rounds/r16_physical_causal")
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|fallback|ABORT|FAILED", re.I)
CANDIDATES = (
    "c_act_b3359",
    "c_fisher_b3350",
    "c_fisher_b3359",
    "c_fisher_sqrt_b3359",
)
TIERS = (("signal_n30", "n=30"), ("gate", "n=100"), ("checkpoint", "n=560"))


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def deepest(tag: str):
    for suffix, label in reversed(TIERS):
        payload = load(ROOT / f"{tag}_{suffix}_t32768_rp120" / "summary.json")
        if payload:
            return label, payload["overall"]
    return None


def predictions(root: Path, tag: str) -> dict[str, bool] | None:
    path = root / f"{tag}_checkpoint_t32768_rp120" / "generations.jsonl"
    if not path.is_file():
        return None
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rows[str(row["example_id"])] = bool(row["correct"])
    return rows


def paired(tag: str) -> str | None:
    baseline = predictions(R16, "c_physical_raw_seed1501")
    candidate = predictions(ROOT, tag)
    if baseline is None or candidate is None or set(baseline) != set(candidate):
        return None
    base_only = sum(baseline[key] and not candidate[key] for key in baseline)
    new_only = sum(candidate[key] and not baseline[key] for key in baseline)
    return f"{tag}: R16-only={base_only}; new-only={new_only}; discordant={base_only + new_only}"


def main() -> None:
    capture = load(ROOT / "live-fisher-capture.json") or {}
    print("ROUND 17 EVIDENCE")
    print(
        "design: physical activation/Fisher 2x2 plus tempered-Fisher robustness; "
        "R16 raw physical C=.932 paired baseline"
    )
    if capture:
        print(
            f"Fisher capture: {capture.get('num_samples')} traces / "
            f"{capture.get('tokens'):,} tokens / {capture.get('supervised_tokens'):,} "
            f"supervised / {capture.get('linear_modules')} linears / "
            f"mean loss {capture.get('mean_completion_loss'):.6f}"
        )
    header = (
        f"{'candidate':<29}{'tier':>8}{'n':>6}{'acc':>8}{'parse':>8}"
        f"{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}"
    )
    print(header)
    print("-" * len(header))
    for tag in CANDIDATES:
        result = deepest(tag)
        if result is None:
            print(f"{tag:<29}{'MISSING':>59}")
            continue
        tier, metrics = result
        finished = metrics.get("accuracy_when_finished")
        fin = "—" if finished is None else f"{finished:.3f}"
        print(
            f"{tag:<29}{tier:>8}{metrics['num_examples']:>6}"
            f"{metrics['accuracy']:>8.3f}{metrics['parse_rate']:>8.3f}"
            f"{metrics['truncation_rate']:>8.3f}"
            f"{metrics['mean_generated_tokens']:>11.0f}{fin:>10}"
        )
        artifact = load(ROOT / f"live-{tag}-artifact.json") or {}
        allocation = load(ROOT / f"live-{tag}-allocation.json") or {}
        print(
            f"  physical {artifact.get('disk_bytes', 0):,}; tensor "
            f"{artifact.get('tensor_bytes', 0):,}; disk margin "
            f"{3_360_000_000 - artifact.get('disk_bytes', 0):,}; objective "
            f"{allocation.get('objective')}; input/output hits "
            f"{allocation.get('sensitivity_tensors_used', 0)}/"
            f"{allocation.get('output_sensitivity_tensors_used', 0)}"
        )

    print("\nPAIRED FLIPS AGAINST ROUND 16 RAW PHYSICAL")
    rows = [value for tag in CANDIDATES if (value := paired(tag))]
    print("\n".join(rows) if rows else "paired checkpoint generations not available")

    print("\nPROGRESS")
    state = load(Path(".work/r17/progress.json"))
    if state:
        done = sum(task["status"] in {"done", "skipped"} for task in state["tasks"])
        print(f"{done}/{len(state['tasks'])} stages complete")
    else:
        print("progress state missing")

    print("\nDIAGNOSTICS")
    rows = []
    for log in round_log_files(ROUND):
        rows.extend(
            f"{log.name}:{number}: {line}"
            for number, line in enumerate(log.read_text(errors="replace").splitlines(), 1)
            if DIAGNOSTIC.search(line)
        )
    print("\n".join(rows[:180]) if rows else "none")


if __name__ == "__main__":
    main()
