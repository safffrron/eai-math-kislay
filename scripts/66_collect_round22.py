#!/usr/bin/env python3
"""Print paste-ready entropy, stochastic-code, and generation evidence for R22."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from eaimath.workspace import round_log_files

ROUND = "r22_entropy_stochastic"
ROOT = Path("experiments/rounds") / ROUND
R18 = Path("experiments/rounds/r18_checkpoint_refinement")
R21 = Path("experiments/rounds/r21_grid_codebooks")
CANDIDATES = (
    "aaac_act_full_lzma",
    "aaac_weight_full_lzma",
    "aaac_act_qkv_z_zlib",
    "aaac_act_qkv_out_zlib",
    "aaac_act_z_out_zlib",
    "sr_all_g05_s2201",
    "sr_all_g10_s2201",
    "sr_all_g10_s2202",
    "sr_all_g20_s2201",
)
TIERS = (("signal_n30", "n=30"), ("gate", "n=100"), ("checkpoint", "n=560"))
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|ABORT|FAILED", re.I)
CEILING = 1_682_400_000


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
    print("ROUND 22 EVIDENCE")
    print("design: 5 AAAC codec/component arms + 4 unbiased stochastic-grid arms")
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
        f"{'candidate':<29}{'tier':>8}{'n':>6}{'acc':>8}{'parse':>8}{'trunc':>8}"
        f"{'mean tok':>11}{'acc|fin':>10}{'disk bytes':>16}{'margin':>14}"
    )
    print(header)
    print("-" * len(header))
    for tag in CANDIDATES:
        result, report = deepest(tag), artifact(tag)
        disk = int(report.get("disk_bytes", 0) or 0)
        margin = CEILING - disk if disk else 0
        if result is None:
            status = "SIZE-REJECTED" if disk >= CEILING else "MISSING"
            print(f"{tag:<29}{status:>40}{disk:>16,}{margin:>14,}")
            continue
        tier, metrics, _sources = result
        finished = metrics.get("accuracy_when_finished")
        fin = "—" if finished is None else f"{finished:.3f}"
        print(
            f"{tag:<29}{tier:>8}{metrics['num_examples']:>6}{metrics['accuracy']:>8.3f}"
            f"{metrics['parse_rate']:>8.3f}{metrics['truncation_rate']:>8.3f}"
            f"{metrics['mean_generated_tokens']:>11.0f}{fin:>10}{disk:>16,}{margin:>14,}"
        )

    print("\nAAAC PHYSICAL AND DISTORTION EVIDENCE")
    for tag in CANDIDATES[:5]:
        report = artifact(tag)
        print(
            f"{tag}: codec={report.get('lossless_codec')}; "
            f"families={report.get('refinement_families')}; "
            f"tensors={report.get('refinement_tensors')}; "
            f"weights={int(report.get('refinement_weights', 0) or 0):,}; "
            f"MSE reduction={fmt(report.get('refinement_mse_reduction'))}; "
            f"raw={int(report.get('raw_artifact_bytes', 0) or 0):,}; "
            f"saving={int(report.get('lossless_savings_bytes', 0) or 0):,}"
        )
    print(
        "Round21 full-zlib references: activation=1,692,627,135 bytes; weight=1,692,486,804 bytes"
    )

    print("\nSTOCHASTIC SUB-GRID EVIDENCE")
    for tag in CANDIDATES[5:]:
        report = artifact(tag)
        print(
            f"{tag}: gain={report.get('refinement_gain')}; seed={report.get('refinement_seed')}; "
            f"changed={int(report.get('refinement_changed_codes', 0) or 0):,}/"
            f"{int(report.get('refinement_weights', 0) or 0):,} "
            f"({fmt(report.get('refinement_changed_fraction'))}); "
            f"absolute_steps={int(report.get('refinement_absolute_code_steps', 0) or 0):,}"
        )
        for component, row in sorted((report.get("refinement_components") or {}).items()):
            print(
                f"  {component}: changed={int(row.get('changed_codes', 0) or 0):,}/"
                f"{int(row.get('weights', 0) or 0):,}; "
                f"fraction={fmt(row.get('changed_fraction'))}; "
                f"rmse={fmt(row.get('projection_rmse'))}"
            )

    print("\nPAIRED FLIPS AGAINST ROUND 18 B FRONTIER AND ROUND 21 IDENTITY CONTROL")
    for tag in CANDIDATES:
        incumbent = paired(R18, "b_postq_jsd_r8", ROOT, tag)
        identity = paired(R21, "grid_gdn_a20", ROOT, tag)
        left = (
            "R18 unavailable"
            if incumbent is None
            else f"R18-only={incumbent['left_only']} new-only={incumbent['right_only']} p={incumbent['p']:.6f}"
        )
        right = (
            "R21 identity unavailable"
            if identity is None
            else f"identity-only={identity['left_only']} new-only={identity['right_only']} p={identity['p']:.6f}"
        )
        print(f"{tag}: {left}; {right}")

    print("\nPREDECLARED CONTRASTS")
    contrast("full weight -> activation", "aaac_weight_full_lzma", "aaac_act_full_lzma")
    contrast("partial QKV+Z -> QKV+out", "aaac_act_qkv_z_zlib", "aaac_act_qkv_out_zlib")
    contrast("partial QKV+Z -> Z+out", "aaac_act_qkv_z_zlib", "aaac_act_z_out_zlib")
    contrast("stochastic gain .5 -> 1", "sr_all_g05_s2201", "sr_all_g10_s2201")
    contrast("stochastic gain 1 -> 2", "sr_all_g10_s2201", "sr_all_g20_s2201")
    contrast("stochastic seed 2201 -> 2202", "sr_all_g10_s2201", "sr_all_g10_s2202")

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
    state = load(Path(".work/r22/progress.json"))
    if state:
        completed = [
            (task["finished_at"] - task.get("started_at", task["finished_at"]), task)
            for task in state["tasks"]
            if task.get("status") == "done" and task.get("finished_at")
        ]
        done = sum(task["status"] in {"done", "skipped"} for task in state["tasks"])
        print(f"{done}/{len(state['tasks'])} stages complete")
        for seconds, task in sorted(completed, reverse=True)[:16]:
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
