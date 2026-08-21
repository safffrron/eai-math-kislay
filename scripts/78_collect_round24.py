#!/usr/bin/env python3
"""Print paste-ready Round-24 closure, proxy, and generation evidence."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files


ROUND_NAME = "r24_frontier_closure"
ROOT = Path("experiments/rounds") / ROUND_NAME
REPORTS = ROOT / "family-reports"
SELECTION = ROOT / "live-promotion-freeze.json"
FAMILIES = (
    "twla",
    "nanoquant",
    "kronq",
    "trellis",
    "externd",
    "recurrent",
    "predictive",
)
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|ABORT|FAILED", re.I)


def load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    value = json.loads(path.read_text())
    return value if isinstance(value, dict) else None


def metrics(tag: str) -> dict | None:
    payload = load(ROOT / tag / "summary.json")
    return None if payload is None else payload.get("overall")


def main() -> None:
    source = load(ROOT / "live-source-audit.json") or {}
    fields = load(ROOT / "live-fields.json") or {}
    selection = load(SELECTION) or {"selected": {}}
    print("ROUND 24 EVIDENCE")
    print(
        "design: 4 pinned upstream audits + 7 real-Qwen3.5 changed-premise screens; "
        "at most one promoted whole-model diagnostic per band"
    )
    print(
        f"fields: {fields.get('num_samples', '—')} traces / {fields.get('tokens', '—')} tokens / "
        f"{len(fields.get('modules', {}))} representative linears / "
        f"cache {fields.get('cache_bytes', 0):,} bytes"
    )
    print("source commits:")
    for name, row in (source.get("sources") or {}).items():
        print(
            f"  {name}: {str(row.get('actual_commit', ''))[:12]}; "
            f"Qwen3.5={row.get('qwen35_mentions')}; GDN={row.get('gdn_mentions')}; "
            f"direct={row.get('direct_qwen35_hybrid_port')}"
        )

    print("\nREPRESENTATIVE CHANGED-PREMISE SCREENS")
    header = (
        f"{'family':<13}{'band':>6}{'projected B':>16}{'margin B':>15}"
        f"{'act-MSE gain':>15}{'recur gain':>13}{'promote':>10}"
    )
    print(header)
    print("-" * len(header))
    reports = {}
    for family in FAMILIES:
        row = load(REPORTS / f"{family}.json")
        if row is None:
            print(f"{family:<13} MISSING")
            continue
        reports[family] = row
        size = int(row["projected_representation_bytes"])
        ceiling = int(row["ceiling_bytes"])
        print(
            f"{family:<13}{row['band']:>6}{size:>16,}{ceiling - size:>15,}"
            f"{100 * row['mean_activation_mse_improvement']:>14.2f}%"
            f"{100 * row['mean_recurrence_drift_improvement']:>12.2f}%"
            f"{str(row['promote']):>10}"
        )
        for probe in row["rows"]:
            candidate = probe["candidate"]
            baseline = probe["baseline"]
            print(
                f"  {probe['role']:<16} {probe['screen_scope']:<22} "
                f"mse {baseline['activation_mse']:.6g}->{candidate['activation_mse']:.6g}; "
                f"cos {candidate['output_cosine']:.6f}; jsd {candidate['output_jsd']:.6g}; "
                f"drift {baseline['recurrence_drift']:.6g}->{candidate['recurrence_drift']:.6g}; "
                f"bytes {baseline['representation_bytes']:,}->{candidate['representation_bytes']:,}"
            )
    print(f"\nfrozen promotions: {selection.get('selected', {})}")

    print("\nGENERATION FUNNEL")
    gen_header = (
        f"{'candidate':<20}{'tier':>12}{'n':>6}{'acc':>8}{'parse':>8}"
        f"{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}"
    )
    print(gen_header)
    print("-" * len(gen_header))
    candidates = ["incumbent_b_r18", "incumbent_c_r18"] + list(
        selection.get("selected", {}).values()
    )
    for candidate in candidates:
        tiers = (
            ("signal_n12", f"{candidate}_signal_n12_t32768_rp120"),
            ("signal_n30", f"{candidate}_signal_n30_t32768_rp120"),
            ("gate", f"{candidate}_gate_t32768_rp120"),
            ("checkpoint", f"{candidate}_checkpoint_t32768_rp120"),
        )
        for tier, tag in tiers:
            row = metrics(tag)
            if row is None:
                continue
            finished = row.get("accuracy_when_finished")
            print(
                f"{candidate:<20}{tier:>12}{row['num_examples']:>6}"
                f"{row['accuracy']:>8.3f}{row['parse_rate']:>8.3f}"
                f"{row['truncation_rate']:>8.3f}{row['mean_generated_tokens']:>11.0f}"
                f"{('—' if finished is None else f'{finished:.3f}'):>10}"
            )
        report = load(ROOT / f"live-{candidate}-candidate.json")
        if report:
            print(
                f"  projected representation {report['projected_representation_bytes']:,}; "
                f"physical status={report['physical_status']}; "
                f"relative weight error={report['relative_weight_error']:.6f}"
            )

    progress = load(Path(".work/r24/progress.json"))
    print("\nSTAGE TIMINGS")
    if progress:
        done = sum(task["status"] in {"done", "skipped"} for task in progress["tasks"])
        print(f"{done}/{len(progress['tasks'])} stages complete")
        timed = []
        for task in progress["tasks"]:
            if task.get("finished_at") and task.get("started_at"):
                timed.append((task["finished_at"] - task["started_at"], task["key"]))
        for seconds, key in sorted(timed, reverse=True)[:15]:
            print(f"  {key}: {seconds / 60:.1f} min")
    else:
        print("progress state missing")

    print("\nDIAGNOSTICS")
    diagnostics = []
    for path in round_log_files(ROUND_NAME):
        diagnostics.extend(
            f"{path.name}:{number}: {line}"
            for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1)
            if DIAGNOSTIC.search(line)
        )
    print("\n".join(diagnostics[:250]) if diagnostics else "none")


if __name__ == "__main__":
    main()
