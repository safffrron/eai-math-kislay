#!/usr/bin/env python3
"""Small CPU-only safety checks for the resumable Round-34 runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(part)
    return result.hexdigest()


def verify_eval(run: Path, snapshot: Path, count: int) -> dict:
    expected = [str(row["example_id"]) for row in map(json.loads, snapshot.open())][:count]
    rows = list(map(json.loads, (run / "generations.jsonl").open()))
    ids = [str(row["example_id"]) for row in rows]
    summary = json.loads((run / "summary.json").read_text())
    if len(ids) != count or len(set(ids)) != count or set(ids) != set(expected):
        raise ValueError(f"{run}: incomplete, duplicate or wrong evaluation IDs")
    if int(summary["overall"]["num_examples"]) != count:
        raise ValueError(f"{run}: summary count does not match raw evidence")
    actual = sum(bool(row["correct"]) for row in rows) / count
    if abs(actual - float(summary["overall"]["accuracy"])) > 1e-9:
        raise ValueError(f"{run}: accuracy does not match raw evidence")
    return {"run": str(run), "examples": count, "verified": True}


def prune(path: Path, root: Path = Path("checkpoints/r34")) -> None:
    """Only remove named reproducible Round-34 intermediates, never ancestors."""
    if ".." in path.parts:
        raise ValueError(f"refusing parent traversal in cleanup: {path}")
    absolute = path.absolute()
    allowed = [root.absolute() / name for name in ("sources", "gptq", "restores")]
    # Reject symlink traversal, including a symlinked checkpoint root.
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError(f"refusing symlink cleanup: {path}")
    if not any(absolute == base or base in absolute.parents for base in allowed):
        raise ValueError(f"not a Round-34 reproducible intermediate: {path}")
    if path.is_dir():
        shutil.rmtree(path)
        print(f"removed reproducible intermediate: {path}")
    elif path.exists():
        path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    contract = subs.add_parser("contract")
    contract.add_argument("--state", type=Path, required=True)
    contract.add_argument("--traces", type=Path, required=True)
    contract.add_argument("--num-gpus", type=int, required=True)
    contract.add_argument("--gpu-memory-utilization", type=float, required=True)
    build_contract = subs.add_parser("build-contract")
    build_contract.add_argument("--state", type=Path, required=True)
    build_contract.add_argument("--specs", nargs="+", required=True)
    build_contract.add_argument("--files", type=Path, nargs="+", required=True)
    verify = subs.add_parser("verify-eval")
    verify.add_argument("--run", type=Path, required=True)
    verify.add_argument("--snapshot", type=Path, required=True)
    verify.add_argument("--count", type=int, required=True)
    clean = subs.add_parser("prune")
    clean.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "build-contract":
        payload = {
            "format": "eaimath-r34-build-contract-v1", "specs": args.specs,
            "files": {str(path): digest(path) for path in args.files},
        }
        if args.state.exists() and json.loads(args.state.read_text()) != payload:
            raise SystemExit("Round-34 frozen plans/source contract changed; refusing mixed builds")
        args.state.parent.mkdir(parents=True, exist_ok=True)
        args.state.write_text(json.dumps(payload, indent=2) + "\n")
        print("frozen physical build contract verified")
    elif args.command == "contract":
        if args.num_gpus < 1:
            raise SystemExit("at least one GPU is required")
        snapshot_root = Path("data/r27_reset")
        payload = {
            "format": "eaimath-r34-invocation-v1",
            "traces_sha256": digest(args.traces),
            "snapshots": {
                name: digest(snapshot_root / name)
                for name in ("gate.jsonl", "checkpoint.jsonl", "termination_dev.jsonl")
            },
            "num_shards": args.num_gpus,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "vllm_multiprocessing": 0,
            "enforce_eager": False,
            "temperature": 0,
            "seed": 3401,
            "repetition_penalty": 1.2,
        }
        if args.state.exists() and json.loads(args.state.read_text()) != payload:
            raise SystemExit(
                "Round-34 invocation changed. Resume with the same trace/snapshot files, GPU "
                "COUNT and memory utilization. Physical GPU IDs may change. Do not mix runs."
            )
        args.state.parent.mkdir(parents=True, exist_ok=True)
        args.state.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload, indent=2))
    elif args.command == "verify-eval":
        print(json.dumps(verify_eval(args.run, args.snapshot, args.count)))
    else:
        for path in args.paths:
            prune(path)


if __name__ == "__main__":
    main()
