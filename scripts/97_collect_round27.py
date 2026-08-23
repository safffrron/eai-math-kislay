#!/usr/bin/env python3
"""Collect paste-ready Round-27 measurement-reset evidence."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.evaluate import MathPrediction, summarize
from eaimath.workspace import round_log_files


ROOT = Path("experiments/rounds/r27_measurement_reset")
PROVENANCE = ROOT / "live-provenance-lock.json"
DIAGNOSTIC = re.compile(r"\b(?:ERROR|WARNING|Traceback|ABORT|FAILED)\b", re.I)
INVOCATION = "===== Round 27 invocation "

RUNS = (
    ("bf16_gate_explicit", "current gate"),
    ("b13_gate_explicit", "current gate"),
    ("b18_gate_explicit", "current gate"),
    ("c18_gate_explicit", "current gate"),
    ("b18_gate_explicit_repeat", "repeat gate"),
    ("c18_gate_explicit_repeat", "repeat gate"),
    ("b18_gate_implicit", "implicit EOS"),
    ("c18_gate_implicit", "implicit EOS"),
    ("b18_termination_t65536", "greedy hard 65k"),
    ("c18_termination_t65536", "greedy hard 65k"),
    ("bf16_official_s2701", "Qwen seed2701"),
    ("b13_official_s2701", "Qwen seed2701"),
    ("b18_official_s2701", "Qwen seed2701"),
    ("c18_official_s2701", "Qwen seed2701"),
    ("bf16_official_s2702", "Qwen seed2702"),
    ("b13_official_s2702", "Qwen seed2702"),
    ("b18_official_s2702", "Qwen seed2702"),
    ("c18_official_s2702", "Qwen seed2702"),
    ("bf16_checkpoint_explicit", "current checkpoint"),
    ("b13_checkpoint_explicit", "current checkpoint"),
    ("b18_checkpoint_explicit", "current checkpoint"),
    ("c18_checkpoint_explicit", "current checkpoint"),
)


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def metrics(tag: str) -> dict | None:
    row = load(ROOT / tag / "summary.json")
    return None if row is None else row.get("overall")


def generations(tag: str) -> list[MathPrediction]:
    path = ROOT / tag / "generations.jsonl"
    if not path.is_file():
        return []
    return [MathPrediction(**json.loads(line)) for line in path.read_text().splitlines() if line]


def hard_subset(tag: str) -> dict | None:
    rows = [row for row in generations(tag) if row.source in {"aime25", "hmmt_feb25"}]
    return summarize(rows) if rows else None


def format_row(tag: str, kind: str, row: dict) -> str:
    finished = row.get("accuracy_when_finished")
    return (
        f"{tag:<34}{kind:<20}{row['num_examples']:>5}{row['accuracy']:>8.3f}"
        f"{row['parse_rate']:>8.3f}{row['truncation_rate']:>8.3f}"
        f"{row['mean_generated_tokens']:>11.0f}"
        f"{('—' if finished is None else f'{finished:.3f}'):>10}"
    )


def diagnostic_matches(path: Path) -> list[str]:
    """Return real diagnostics from the latest invocation in an append-only log."""
    lines = path.read_text(errors="replace").splitlines()
    start = 0
    if path.name == "runner.log":
        markers = [index for index, line in enumerate(lines) if INVOCATION in line]
        if markers:
            start = markers[-1]
    return [
        f"{path.name}:{number}: {line}"
        for number, line in enumerate(lines[start:], start + 1)
        if DIAGNOSTIC.search(line)
    ]


def main() -> None:
    print("ROUND 27 RESET EVIDENCE")
    print("design: no new compression; immutable snapshots + provenance + EOS/repeat/protocol audit")
    provenance = load(PROVENANCE)
    if provenance is None:
        raise SystemExit(f"provenance lock missing: {PROVENANCE}")
    print(f"model revision: {provenance['model']['resolved_revision']}")
    print("dataset revisions: " + json.dumps(provenance["dataset_revisions"], sort_keys=True))
    print("snapshot hashes:")
    for name, row in provenance["snapshots"].items():
        print(f"  {name:<20} n={row['num_examples']:<4} sha256={row['sha256']}")

    print("\nDENOMINATOR AUDIT")
    for name, value in provenance["denominators"].items():
        print(f"  {name:<28} {value:,} bytes")
    for name, row in provenance["artifacts"].items():
        percentages = ", ".join(
            f"{key}={value:.3f}%" for key, value in row["percent_of_denominator"].items()
            if value is not None
        )
        print(f"  {name:<24} {row['bytes']:,} bytes; {percentages}")

    print("\nALL RESET RUNS")
    header = (
        f"{'run':<34}{'protocol':<20}{'n':>5}{'acc':>8}{'parse':>8}"
        f"{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}"
    )
    print(header)
    print("-" * len(header))
    missing = []
    collected = {}
    for tag, kind in RUNS:
        row = metrics(tag)
        if row is None:
            missing.append(tag)
            continue
        collected[tag] = row
        print(format_row(tag, kind, row))

    comparisons = {
        "b18_repeat": load(ROOT / "live-b18-repeat-comparison.json"),
        "c18_repeat": load(ROOT / "live-c18-repeat-comparison.json"),
        "b18_eos": load(ROOT / "live-b18-eos-comparison.json"),
        "c18_eos": load(ROOT / "live-c18-eos-comparison.json"),
    }
    print("\nREPRODUCIBILITY AND EOS")
    for name, row in comparisons.items():
        if row is None:
            print(f"  {name}: missing")
            continue
        print(
            f"  {name:<12} exact={row['exact_match']}; "
            f"response changes={row['changed_fields']['response']}; "
            f"finish changes={row['changed_fields']['finished']}; "
            f"correct flips={row['paired_correctness']}"
        )

    print("\n32K -> 65K HARD-TERMINATION CONTRAST")
    cap_contrasts = {}
    for model in ("b18", "c18"):
        at32 = hard_subset(f"{model}_checkpoint_explicit")
        at65 = metrics(f"{model}_termination_t65536")
        if at32 is None or at65 is None:
            print(f"  {model}: missing")
            continue
        cap_contrasts[model] = {"t32768": at32, "t65536": at65}
        print(
            f"  {model}: acc {at32['accuracy']:.3f}->{at65['accuracy']:.3f}; "
            f"trunc {at32['truncation_rate']:.3f}->{at65['truncation_rate']:.3f}; "
            f"mean tok {at32['mean_generated_tokens']:.0f}->{at65['mean_generated_tokens']:.0f}"
        )

    print("\nQWEN-STYLE 65K PROTOCOL TWO-SEED RANGE")
    sample_ranges = {}
    for model in ("bf16", "b13", "b18", "c18"):
        rows = [metrics(f"{model}_official_s{seed}") for seed in (2701, 2702)]
        if any(row is None for row in rows):
            print(f"  {model}: missing")
            continue
        accuracy = [row["accuracy"] for row in rows]
        truncation = [row["truncation_rate"] for row in rows]
        sample_ranges[model] = {"accuracy": accuracy, "truncation": truncation}
        print(
            f"  {model}: acc mean={sum(accuracy)/2:.3f} range={min(accuracy):.3f}-{max(accuracy):.3f}; "
            f"trunc mean={sum(truncation)/2:.3f}"
        )

    historical = {"b13": 0.850, "b18": 0.871, "c18": 0.918}
    print("\nMATCHED CHECKPOINT DRIFT FROM ROUND 23")
    drift = {}
    for model, old in historical.items():
        row = metrics(f"{model}_checkpoint_explicit")
        if row is None:
            continue
        drift[model] = row["accuracy"] - old
        print(f"  {model}: R23={old:.3f}; R27={row['accuracy']:.3f}; delta={drift[model]:+.3f}")

    repeat_exact = all(
        row is not None and row["exact_match"]
        for name, row in comparisons.items() if name.endswith("repeat")
    )
    eos_observed_change = any(
        row is not None and row["changed_fields"]["response"] > 0
        for name, row in comparisons.items() if name.endswith("eos")
    )
    # A changed EOS run is causal evidence only when the same model's exact
    # repeat is stable. B changes on every replay; C is stable and unchanged
    # by explicit stops. Round 27 therefore observes changes but attributes
    # none of them to EOS.
    eos_causal = any(
        comparisons.get(f"{model}_repeat") is not None
        and comparisons[f"{model}_repeat"]["exact_match"]
        and comparisons.get(f"{model}_eos") is not None
        and comparisons[f"{model}_eos"]["changed_fields"]["response"] > 0
        for model in ("b18", "c18")
    )
    report = {
        "format": "eaimath-round27-reset-report-v1",
        "status": "complete" if not missing else "incomplete",
        "missing_runs": missing,
        "deterministic_replicates_exact": repeat_exact,
        "explicit_eos_changes_outputs": eos_observed_change,
        "explicit_eos_causal_effect_detected": eos_causal,
        "explicit_eos_interpretation": (
            "B differences are confounded by non-exact replay; C replay is exact "
            "and explicit/implicit outputs are identical"
        ),
        "cap_contrasts": cap_contrasts,
        "sample_ranges": sample_ranges,
        "checkpoint_drift_from_r23": drift,
        "selection": None,
        "new_compression_method": False,
    }
    (ROOT / "live-reset-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\nRESET VERDICT")
    print(json.dumps(report, indent=2))

    print("\nDIAGNOSTICS")
    matches = []
    for path in round_log_files("r27_measurement_reset"):
        matches.extend(diagnostic_matches(path))
    print("\n".join(matches[:250]) if matches else "none")


if __name__ == "__main__":
    main()
