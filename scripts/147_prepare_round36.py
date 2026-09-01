#!/usr/bin/env python3
"""Freeze post-selection hard benchmarks and audit overlap with project data."""
from __future__ import annotations

import json
from pathlib import Path

from eaimath.frontier35 import problem_key
from eaimath.frontier36 import atomic_json, sha256

OUT = Path("data/r36")
RIMO_REVISION = "0ae65a7ac547405c234c30fbc6ae177ecb122a0f"


def rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_frozen(path: Path, values):
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in values)
    if path.exists() and path.read_text() != text:
        raise ValueError(f"refusing to replace frozen Round-36 benchmark: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(text); temporary.replace(path)


def main():
    manifest = OUT / "manifest.json"
    if manifest.exists():
        report = json.loads(manifest.read_text())
        for name, digest in report["files"].items():
            if sha256(OUT / name) != digest:
                raise ValueError(f"frozen benchmark changed: {name}")
        print(json.dumps(report, indent=2)); return
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download
    blocked = set()
    for path in sorted(Path("data").rglob("*.jsonl")):
        if OUT in path.parents:
            continue
        for row in rows(path):
            if row.get("problem"):
                blocked.add(problem_key(str(row["problem"])))
    fresh, overlap = [], []
    revisions = {}
    api = HfApi()
    for repo, source in (("MathArena/aime_2026", "aime_2026"),
                         ("MathArena/hmmt_feb_2026", "hmmt_feb_2026")):
        revisions[repo] = api.dataset_info(repo).sha
        dataset = load_dataset(repo, split="train", revision=revisions[repo])
        for number, row in enumerate(dataset, 1):
            key = problem_key(str(row["problem"]))
            item = {"example_id": f"r36-{source}:{row.get('problem_idx', number)}",
                    "problem": str(row["problem"]), "answer": str(row["answer"]),
                    "source": source, "metadata": {"problem_sha256": key,
                    "problem_type": row.get("problem_type")}}
            (overlap if key in blocked else fresh).append(item)
            blocked.add(key)
    # The Hub dataset builder currently mixes proof and numeric schemas. Read
    # the pinned numeric JSONL directly so a remote viewer/config bug cannot
    # silently substitute RIMO-P or mutate the 335-row evaluation.
    rimo_file = Path(hf_hub_download("ziye2chen/RIMO", "RIMO-N.jsonl",
                                    repo_type="dataset", revision=RIMO_REVISION))
    rimo = rows(rimo_file)
    if len(rimo) != 335:
        raise ValueError(f"expected RIMO-N335, received {len(rimo)} rows")
    for number, row in enumerate(rimo, 1):
        key = problem_key(str(row["problem"]))
        item = {"example_id": f"r36-rimo:{row.get('problem_id', number)}",
                "problem": str(row["problem"]), "answer": str(row["answer"]),
                "source": "rimo_n335", "metadata": {"problem_sha256": key,
                "type": row.get("type")}}
        (overlap if key in blocked else fresh).append(item)
        blocked.add(key)
    if overlap:
        raise ValueError(f"fresh benchmark overlaps prior project data: {len(overlap)} rows")
    if len(fresh) != 398 or len({r["example_id"] for r in fresh}) != 398:
        raise ValueError("fresh benchmark is incomplete or has duplicate IDs")
    write_frozen(OUT / "fresh398.jsonl", fresh)
    write_frozen(OUT / "contest63.jsonl", [r for r in fresh if r["source"] != "rimo_n335"])
    write_frozen(OUT / "rimo335.jsonl", [r for r in fresh if r["source"] == "rimo_n335"])
    report = {"format": "eaimath-r36-benchmarks-v1", "created_after_r35": True,
              "selection_blind": True, "rows": {"fresh398.jsonl": 398,
              "contest63.jsonl": 63, "rimo335.jsonl": 335},
              "sources": {f"MathArena/aime_2026@{revisions['MathArena/aime_2026']}": 30,
                          f"MathArena/hmmt_feb_2026@{revisions['MathArena/hmmt_feb_2026']}": 33,
                          f"ziye2chen/RIMO@{RIMO_REVISION}:RIMO-N.jsonl": 335},
              "files": {name: sha256(OUT / name) for name in
                        ("fresh398.jsonl", "contest63.jsonl", "rimo335.jsonl")}}
    atomic_json(manifest, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
