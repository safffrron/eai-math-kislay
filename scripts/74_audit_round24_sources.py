#!/usr/bin/env python3
"""Audit pinned upstream sources without importing them into the eai runtime."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


PINNED = {
    "twla": {
        "url": "https://github.com/Kishon-zzx/TWLA.git",
        "commit": "805cbb9887c66fb894f88935e2bcfd5399f384a5",
        "license": "Apache-2.0",
    },
    "nanoquant": {
        "url": "https://github.com/SamsungLabs/NanoQuant.git",
        "commit": "a9e0a430881ff80d83b622c3129e330dc33c04f5",
        "license": "Apache-2.0",
    },
    "kronq": {
        "url": "https://github.com/Intelligent-Computing-Lab-Panda/KronQ.git",
        "commit": "c1f84d2f556a2906bd8ac8e0faebe42a9faaf10b",
        "license": "research-source audit required",
    },
    "quip_sharp": {
        "url": "https://github.com/Cornell-RelaxML/quip-sharp.git",
        "commit": "1d8f873e9a2a8b86b12bb1064c312c5689b77d98",
        "license": "BSD-3-Clause",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(".work/r24/sources"))
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def git(path: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), *args], text=True, stderr=subprocess.STDOUT
    ).strip()


def text_inventory(path: Path) -> str:
    parts = []
    for candidate in path.rglob("*"):
        if not candidate.is_file() or candidate.stat().st_size > 2_000_000:
            continue
        if candidate.suffix.lower() not in {
            ".py",
            ".md",
            ".json",
            ".yaml",
            ".yml",
            ".toml",
            ".txt",
        } and candidate.name.upper() not in {"LICENSE", "NOTICE"}:
            continue
        parts.append(candidate.read_text(errors="ignore").lower())
    return "\n".join(parts)


def main() -> None:
    args = parse_args()
    rows = {}
    for name, expected in PINNED.items():
        path = args.source_root / name
        if not (path / ".git").is_dir():
            raise SystemExit(f"missing pinned source checkout: {path}")
        actual = git(path, "rev-parse", "HEAD")
        if actual != expected["commit"]:
            raise SystemExit(
                f"source commit mismatch for {name}: expected {expected['commit']}, got {actual}"
            )
        inventory = text_inventory(path)
        qwen3 = "qwen3" in inventory or "qwen-3" in inventory
        qwen35 = "qwen3_5" in inventory or "qwen3.5" in inventory
        gdn = "gated deltanet" in inventory or "linear_attn" in inventory or "gdn" in inventory
        rows[name] = {
            **expected,
            "path": str(path),
            "actual_commit": actual,
            "qwen3_mentions": qwen3,
            "qwen35_mentions": qwen35,
            "gdn_mentions": gdn,
            "direct_qwen35_hybrid_port": bool(qwen35 and gdn),
            "installed_into_eai": False,
        }
    payload = {
        "format": "eaimath-r24-source-audit-v1",
        "sources": rows,
        "paper_only": {
            "externd": "arXiv:2607.13511; no official implementation was located",
            "recurrent_ternary_kd": "project-native changed-premise test",
            "permutation_predictive": "project-native changed-premise test",
        },
        "policy": (
            "Pinned source is inspected but not installed. Project-native tensor ports must "
            "cover MLP, full attention, and Qwen3.5 GDN explicitly."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print("ROUND 24 SOURCE AUDIT")
    for name, row in rows.items():
        print(
            f"{name:<12} {row['actual_commit'][:12]} license={row['license']}; "
            f"Qwen3={row['qwen3_mentions']}; Qwen3.5={row['qwen35_mentions']}; "
            f"GDN={row['gdn_mentions']}; direct_port={row['direct_qwen35_hybrid_port']}"
        )
    print("source audit: PASS; no foreign package imported into eai")


if __name__ == "__main__":
    main()
