#!/usr/bin/env python3
"""Freeze Round-27 model/data provenance and immutable evaluation snapshots."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path

from eaimath.data import REGISTRY, SUITES, load_dataset_examples
from eaimath.model import load_tokenizer, tokenizer_special_token_metadata


FORMAT = "eaimath-round27-provenance-v1"
PACKAGES = (
    "torch", "transformers", "vllm", "datasets", "huggingface-hub",
    "gptqmodel", "peft", "safetensors", "numpy", "math-verify",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--b-artifact", type=Path, required=True)
    parser.add_argument("--b-keep-ids", type=Path, required=True)
    parser.add_argument("--b-adapter", type=Path, required=True)
    parser.add_argument("--b-package", type=Path, required=True)
    parser.add_argument("--c-artifact", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_bytes(path: Path) -> int:
    return sum(row.stat().st_size for row in path.rglob("*") if row.is_file())


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for row in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(str(row.relative_to(path)).encode())
        digest.update(b"\0")
        digest.update(sha256(row).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def atomic_jsonl(path: Path, examples: list) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        for example in examples:
            handle.write(json.dumps(asdict(example), sort_keys=True) + "\n")
    temporary.replace(path)
    return {
        "path": str(path),
        "num_examples": len(examples),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "example_ids_sha256": hashlib.sha256(
            "\n".join(example.example_id for example in examples).encode()
        ).hexdigest(),
        "sources": sorted({example.source for example in examples}),
    }


def verify_existing(args: argparse.Namespace) -> bool:
    if not args.out.is_file():
        return False
    lock = json.loads(args.out.read_text())
    if lock.get("format") != FORMAT:
        raise SystemExit(f"invalid existing provenance lock: {args.out}")
    for row in lock.get("snapshots", {}).values():
        path = Path(row["path"])
        if not path.is_file() or sha256(path) != row["sha256"]:
            raise SystemExit(f"frozen evaluation snapshot is missing or changed: {path}")
    for row in lock.get("artifacts", {}).values():
        path = Path(row["path"])
        if not path.exists():
            raise SystemExit(f"frozen frontier input is missing: {path}")
        actual = tree_sha256(path) if path.is_dir() else sha256(path)
        if row.get("sha256") and actual != row["sha256"]:
            raise SystemExit(f"frozen frontier input changed: {path}")
    print(f"existing Round-27 provenance lock verified: {args.out}")
    return True


def git(*parts: str) -> str:
    return subprocess.check_output(("git", *parts), text=True).strip()


def package_versions() -> dict[str, str | None]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def main() -> None:
    args = parse_args()
    if verify_existing(args):
        return
    for path in (
        args.source, args.b_artifact, args.b_keep_ids, args.b_adapter,
        args.b_package, args.c_artifact,
    ):
        if not path.exists():
            raise SystemExit(f"provenance input missing: {path}")

    # Exercise the exact local tokenizer API before doing Hub requests and
    # snapshot work.  If the installed Transformers release changed an
    # optional tokenizer attribute, fail in seconds rather than at the end of
    # provenance capture.
    tokenizer = load_tokenizer(str(args.source))
    tokenizer_metadata = tokenizer_special_token_metadata(tokenizer)
    json.dumps(tokenizer_metadata)
    generation_path = args.source / "generation_config.json"
    generation = json.loads(generation_path.read_text()) if generation_path.is_file() else {}

    from huggingface_hub import HfApi

    api = HfApi()
    model_info = api.model_info(args.model, files_metadata=True)
    dataset_revisions: dict[str, str] = {}
    for spec in REGISTRY.values():
        if spec.hf_id not in dataset_revisions:
            dataset_revisions[spec.hf_id] = api.dataset_info(spec.hf_id).sha

    snapshots = {}
    suite_map = {
        "gate": SUITES["gate"],
        "checkpoint": SUITES["checkpoint"],
        "termination_dev": ["aime25", "hmmt_feb25"],
        # It has been opened repeatedly and is intentionally renamed here.
        "legacy_holdout_dev": SUITES["holdout"],
    }
    for suite, names in suite_map.items():
        examples = []
        for name in names:
            spec = REGISTRY[name]
            examples.extend(
                load_dataset_examples(
                    spec,
                    revision=dataset_revisions[spec.hf_id],
                )
            )
        snapshots[suite] = atomic_jsonl(args.snapshot_dir / f"{suite}.jsonl", examples)

    b_package = json.loads(args.b_package.read_text())
    keep_ids = {int(value) for value in json.loads(args.b_keep_ids.read_text())}
    missing_stops = sorted({248044, 248046} - keep_ids)
    if missing_stops:
        raise SystemExit(
            "retained B vocabulary cannot emit required Qwen stop ids: "
            + ", ".join(map(str, missing_stops))
        )
    c_metadata_path = Path(str(args.c_artifact) + ".json")
    c_metadata = json.loads(c_metadata_path.read_text()) if c_metadata_path.is_file() else {}
    artifacts = {
        "short2500_bf16_source": {
            "path": str(args.source),
            "bytes": tree_bytes(args.source),
            "sha256": tree_sha256(args.source),
        },
        "r13_b_base": {
            "path": str(args.b_artifact),
            "bytes": args.b_artifact.stat().st_size,
            "sha256": sha256(args.b_artifact),
        },
        "r13_b_keep_ids": {
            "path": str(args.b_keep_ids),
            "bytes": args.b_keep_ids.stat().st_size,
            "sha256": sha256(args.b_keep_ids),
        },
        "r18_b_adapter": {
            "path": str(args.b_adapter),
            "bytes": tree_bytes(args.b_adapter),
            "sha256": tree_sha256(args.b_adapter),
        },
        "r18_b_package": {
            "path": str(args.b_package),
            "bytes": int(b_package["total_bytes"]),
            "sha256": sha256(args.b_package),
        },
        "r18_c_artifact": {
            "path": str(args.c_artifact),
            "bytes": args.c_artifact.stat().st_size,
            "sha256": sha256(args.c_artifact),
            "tensor_bytes": c_metadata.get("tensor_bytes"),
        },
    }

    sibling_sizes = {
        sibling.rfilename: sibling.size
        for sibling in model_info.siblings
        if getattr(sibling, "size", None) is not None
    }
    full_repo_bytes = sum(sibling_sizes.values())
    weight_bytes = sum(
        size for name, size in sibling_sizes.items()
        if name.endswith((".safetensors", ".bin"))
    )
    denominators = {
        "historical_text_only": 8_412_000_000,
        "known_full_repo_estimate": 9_313_000_000,
        "resolved_hf_weight_files": weight_bytes,
        "resolved_hf_all_files": full_repo_bytes,
    }
    for row in artifacts.values():
        row["percent_of_denominator"] = {
            name: 100.0 * row["bytes"] / size if size else None
            for name, size in denominators.items()
        }

    payload = {
        "format": FORMAT,
        "purpose": "measurement reset; no model selection and no new compression method",
        "git": {
            "commit": git("rev-parse", "HEAD"),
            "status": git("status", "--porcelain"),
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": package_versions(),
        },
        "model": {
            "id": args.model,
            "resolved_revision": model_info.sha,
            "hf_weight_file_bytes": weight_bytes,
            "hf_all_file_bytes": full_repo_bytes,
            "files": sibling_sizes,
        },
        "tokenizer": {
            "source": str(args.source),
            **tokenizer_metadata,
            "generation_config_eos_token_id": generation.get("eos_token_id"),
            "explicit_reset_stop_token_ids": [248044, 248046],
        },
        "dataset_revisions": dataset_revisions,
        "snapshots": snapshots,
        "denominators": denominators,
        "artifacts": artifacts,
        "policy": {
            "gate_checkpoint_legacy_holdout_are_development": True,
            "legacy_holdout_must_not_select_round27_model": True,
            "new_sealed_test_exists": False,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.out)
    print(json.dumps({
        "lock": str(args.out),
        "model_revision": model_info.sha,
        "dataset_revisions": dataset_revisions,
        "snapshots": snapshots,
        "denominators": denominators,
    }, indent=2))


if __name__ == "__main__":
    main()
