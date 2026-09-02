#!/usr/bin/env python3
"""Freeze a fresh RIMO audit and the explicitly historical contest recheck."""
from __future__ import annotations

import json
from pathlib import Path

from eaimath.frontier35 import problem_key
from eaimath.frontier36 import atomic_json, sha256

OUT = Path("data/r36")
RIMO_REVISION = "0ae65a7ac547405c234c30fbc6ae177ecb122a0f"
LEGACY_CONTEST = Path("data/r27_reset/legacy_holdout_dev.jsonl")
LEGACY_CONTEST_SHA256 = "2103478ebe871984e6bc2d7453dc6287e2e31033c7ff8cb0b20922bfcb1228a0"


def rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_frozen(path: Path, values):
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in values)
    if path.exists() and path.read_text() != text:
        raise ValueError(f"refusing to replace frozen Round-36 benchmark: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(text); temporary.replace(path)


def fresh_rimo_rows(values, blocked):
    fresh, overlap = [], []
    for number, row in enumerate(values, 1):
        key = problem_key(str(row["problem"]))
        item = {"example_id": f"r36-rimo:{row.get('problem_id', number)}",
                "problem": str(row["problem"]), "answer": str(row["answer"]),
                "source": "rimo_n335", "metadata": {"problem_sha256": key,
                "type": row.get("type")}}
        (overlap if key in blocked else fresh).append(item)
        blocked.add(key)
    return fresh, overlap


def main():
    manifest = OUT / "manifest.json"
    if manifest.exists():
        report = json.loads(manifest.read_text())
        for name, digest in report["files"].items():
            if sha256(OUT / name) != digest:
                raise ValueError(f"frozen benchmark changed: {name}")
        print(json.dumps(report, indent=2)); return
    from huggingface_hub import hf_hub_download
    if not LEGACY_CONTEST.is_file():
        raise ValueError(f"frozen historical contest audit is missing: {LEGACY_CONTEST}")
    if sha256(LEGACY_CONTEST) != LEGACY_CONTEST_SHA256:
        raise ValueError("frozen historical contest audit changed")
    contest = rows(LEGACY_CONTEST)
    if len(contest) != 63 or len({problem_key(str(row["problem"])) for row in contest}) != 63:
        raise ValueError("expected 63 unique historical AIME26/HMMT-Feb26 rows")
    blocked = set()
    for path in sorted(Path("data").rglob("*.jsonl")):
        if OUT in path.parents:
            continue
        for row in rows(path):
            if row.get("problem"):
                blocked.add(problem_key(str(row["problem"])))
    # AIME26/HMMT-Feb26 were already used as the Week-2 holdout. They remain a
    # useful second-seed robustness audit but are never represented as fresh.
    contest_overlap = sum(problem_key(str(row["problem"])) in blocked for row in contest)

    # Read pinned numeric JSONL directly so a remote viewer/config bug cannot
    # silently substitute RIMO-P or mutate the genuinely unseen 335-row audit.
    rimo_file = Path(hf_hub_download("ziye2chen/RIMO", "RIMO-N.jsonl",
                                    repo_type="dataset", revision=RIMO_REVISION))
    rimo = rows(rimo_file)
    if len(rimo) != 335:
        raise ValueError(f"expected RIMO-N335, received {len(rimo)} rows")
    fresh, overlap = fresh_rimo_rows(rimo, blocked)
    if overlap:
        raise ValueError(f"fresh RIMO benchmark overlaps prior project data: {len(overlap)} rows")
    if len(fresh) != 335 or len({r["example_id"] for r in fresh}) != 335:
        raise ValueError("fresh RIMO benchmark is incomplete or has duplicate IDs")
    write_frozen(OUT / "rimo335.jsonl", fresh)
    write_frozen(OUT / "contest63.jsonl", contest)
    report = {"format": "eaimath-r36-benchmarks-v2", "created_after_nomination": True,
              "selection_blind": True, "rows": {"rimo335.jsonl": 335,
              "contest63.jsonl": 63},
              "fresh_rows": 335, "historical_recheck_rows": 63,
              "historical_recheck_prior_overlap": contest_overlap,
              "sources": {f"ziye2chen/RIMO@{RIMO_REVISION}:RIMO-N.jsonl": 335,
                          f"{LEGACY_CONTEST}@{LEGACY_CONTEST_SHA256}": 63},
              "interpretation": "RIMO-N335 is project-disjoint fresh evidence. "
                                "AIME26/HMMT-Feb26 were the Week-2 holdout and are "
                                "retained only as a labelled second-seed recheck.",
              "files": {name: sha256(OUT / name) for name in
                        ("rimo335.jsonl", "contest63.jsonl")}}
    atomic_json(manifest, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
