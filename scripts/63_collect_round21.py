#!/usr/bin/env python3
"""Print paste-ready physical, mechanism, and generation evidence for R21."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from eaimath.workspace import round_log_files

ROUND = "r21_grid_codebooks"
ROOT = Path("experiments/rounds") / ROUND
R18 = Path("experiments/rounds/r18_checkpoint_refinement")
CANDIDATES = (
    "grid_all_a05",
    "grid_all_a10",
    "grid_all_a20",
    "grid_all_a40",
    "grid_attention_a20",
    "grid_gdn_a20",
    "aaac_gdn_activation",
    "aaac_gdn_weight",
)
TIERS = (("signal_n30", "n=30"), ("gate", "n=100"), ("checkpoint", "n=560"))
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|ABORT|FAILED", re.I)


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def deepest(tag: str) -> tuple[str, dict, dict] | None:
    for suffix, label in reversed(TIERS):
        payload = load(ROOT / f"{tag}_{suffix}_t32768_rp120" / "summary.json")
        if payload:
            return label, payload["overall"], payload.get("by_source", {})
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


def exact_binomial(left: int, right: int) -> float:
    n = left + right
    if not n:
        return 1.0
    low = min(left, right)
    return min(1.0, 2 * sum(math.comb(n, index) for index in range(low + 1)) / 2**n)


def paired(left_root: Path, left_tag: str, right_root: Path, right_tag: str) -> dict | None:
    left, right = predictions(left_root, left_tag), predictions(right_root, right_tag)
    if left is None or right is None or set(left) != set(right):
        return None
    left_only = sum(left[key] and not right[key] for key in left)
    right_only = sum(right[key] and not left[key] for key in left)
    return {
        "left_only": left_only,
        "right_only": right_only,
        "discordant": left_only + right_only,
        "p": exact_binomial(left_only, right_only),
    }


def artifact(tag: str) -> dict:
    return load(ROOT / f"live-{tag}-artifact.json") or {}


def fmt(value: object, digits: int = 6) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def contrast(label: str, left: str, right: str) -> None:
    a, b = deepest(left), deepest(right)
    delta = None
    if a and b and a[0] == b[0] == "n=560":
        delta = b[1]["accuracy"] - a[1]["accuracy"]
    flips = paired(ROOT, left, ROOT, right)
    delta_text = "—" if delta is None else f"{delta:+.3f}"
    if flips:
        print(
            f"{label}: delta={delta_text}; left-only={flips['left_only']}; "
            f"right-only={flips['right_only']}; discordant={flips['discordant']}; "
            f"exact p={flips['p']:.6f}"
        )
    else:
        print(f"{label}: delta={delta_text}; paired checkpoint generations unavailable")


def main() -> None:
    print("ROUND 21 EVIDENCE")
    print("design: 6 frozen-grid correction projections + 2 physical dual-codebook W4 GDN arms")
    sensitivity = load(ROOT / "live-sensitivity.json") or {}
    print(
        "activation field: "
        f"{sensitivity.get('num_samples', '—')} traces / "
        f"{sensitivity.get('tokens', '—')} tokens / "
        f"{sensitivity.get('captured_positions', '—')} positions / "
        f"{sensitivity.get('linear_modules', '—')} linears"
    )

    print("\nFINAL PHYSICAL FUNNEL")
    header = (
        f"{'candidate':<27}{'tier':>8}{'n':>6}{'acc':>8}{'parse':>8}{'trunc':>8}"
        f"{'mean tok':>11}{'acc|fin':>10}{'disk bytes':>16}{'margin':>14}"
    )
    print(header)
    print("-" * len(header))
    for tag in CANDIDATES:
        result, report = deepest(tag), artifact(tag)
        disk = int(report.get("disk_bytes", 0) or 0)
        margin = int(report.get("margin_bytes", 1_682_400_000 - disk) or 0) if disk else 0
        if result is None:
            status = "SIZE-REJECTED" if disk >= 1_682_400_000 else "MISSING"
            print(f"{tag:<27}{status:>40}{disk:>16,}{margin:>14,}")
            continue
        tier, metrics, _sources = result
        finished = metrics.get("accuracy_when_finished")
        fin = "—" if finished is None else f"{finished:.3f}"
        print(
            f"{tag:<27}{tier:>8}{metrics['num_examples']:>6}{metrics['accuracy']:>8.3f}"
            f"{metrics['parse_rate']:>8.3f}{metrics['truncation_rate']:>8.3f}"
            f"{metrics['mean_generated_tokens']:>11.0f}{fin:>10}{disk:>16,}{margin:>14,}"
        )

    print("\nFROZEN-GRID MECHANISM EVIDENCE")
    for tag in CANDIDATES[:6]:
        report = artifact(tag)
        changed = int(report.get("refinement_changed_codes", 0) or 0)
        total = int(report.get("refinement_weights", 0) or 0)
        fraction = report.get("refinement_changed_fraction")
        if fraction is None and total:
            fraction = changed / total
        print(
            f"{tag}: alpha={report.get('refinement_alpha')}; "
            f"profile={report.get('refinement_profile')}; "
            f"changed={changed:,}/{total:,} ({fmt(fraction)}); "
            f"raw={int(report.get('tensor_bytes', 0) or 0):,}; "
            f"zlib_saving={int(report.get('lossless_savings_bytes', 0) or 0):,}"
        )
        for component, row in sorted((report.get("refinement_components") or {}).items()):
            print(
                f"  {component}: tensors={row.get('tensors')}; "
                f"changed={int(row.get('changed_codes', 0) or 0):,}/"
                f"{int(row.get('weights', 0) or 0):,}; "
                f"fraction={fmt(row.get('changed_fraction'))}; "
                f"rmse={fmt(row.get('projection_rmse'))}"
            )

    print("\nADAPTIVE-CODEBOOK MECHANISM EVIDENCE")
    for tag in CANDIDATES[6:]:
        report = artifact(tag)
        baseline = report.get("refinement_baseline_mse")
        adaptive = report.get("refinement_adaptive_mse")
        reduction = report.get("refinement_mse_reduction")
        if reduction is None and baseline not in (None, 0) and adaptive is not None:
            reduction = 1 - float(adaptive) / float(baseline)
        replaced = int(report.get("refinement_tensors", 0) or 0)
        print(
            f"{tag}: objective={report.get('refinement_mode')}; tensors={replaced}; "
            f"weights={int(report.get('refinement_weights', 0) or 0):,}; "
            f"GPTQ_MSE={fmt(baseline)}; codebook_MSE={fmt(adaptive)}; "
            f"reduction={fmt(reduction)}; codebook_bytes={64 * replaced:,}"
        )

    print("\nPAIRED FLIPS AGAINST ROUND 18 B FRONTIER")
    for tag in CANDIDATES:
        flips = paired(R18, "b_postq_jsd_r8", ROOT, tag)
        if flips:
            print(
                f"{tag}: R18-only={flips['left_only']}; new-only={flips['right_only']}; "
                f"discordant={flips['discordant']}; exact p={flips['p']:.6f}"
            )
        else:
            print(f"{tag}: paired checkpoint generations unavailable")

    print("\nPREDECLARED CONTRASTS")
    contrast("alpha .5 -> 1", "grid_all_a05", "grid_all_a10")
    contrast("alpha 1 -> 2", "grid_all_a10", "grid_all_a20")
    contrast("alpha 2 -> 4", "grid_all_a20", "grid_all_a40")
    contrast("all vs attention at alpha2", "grid_all_a20", "grid_attention_a20")
    contrast("attention vs GDN at alpha2", "grid_attention_a20", "grid_gdn_a20")
    contrast("weight vs activation codebook", "aaac_gdn_weight", "aaac_gdn_activation")

    print("\nPER-DATASET CHECKPOINT METRICS")
    for tag in CANDIDATES:
        result = deepest(tag)
        if not result or result[0] != "n=560":
            continue
        values = "; ".join(
            f"{source} n={row['num_examples']} acc={row['accuracy']:.3f} trunc={row['truncation_rate']:.3f}"
            for source, row in sorted(result[2].items())
        )
        print(f"{tag}: {values}")

    print("\nSTAGE TIMINGS")
    state = load(Path(".work/r21/progress.json"))
    if state:
        completed = [
            (task["finished_at"] - task.get("started_at", task["finished_at"]), task)
            for task in state["tasks"]
            if task.get("status") == "done" and task.get("finished_at")
        ]
        done = sum(task["status"] in {"done", "skipped"} for task in state["tasks"])
        print(f"{done}/{len(state['tasks'])} stages complete")
        for seconds, task in sorted(completed, reverse=True)[:14]:
            print(f"  {task['key']}: {seconds / 60:.1f} min")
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
    print("\n".join(rows[:200]) if rows else "none")


if __name__ == "__main__":
    main()
