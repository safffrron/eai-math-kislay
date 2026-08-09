#!/usr/bin/env python3
"""Fail fast on Round 8 environment, data, GPU, and API incompatibilities."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

EXACT_VERSIONS = {
    "gptqmodel": "7.3.2",
    "vllm": "0.19.1",
    "torch": "2.10.0",
    "transformers": "5.14.1",
    "protobuf": "7.35.1",
    "compressed-tensors": "0.15.0.1",
}
MIN_FREE_DISK_GB = 60
RECOMMENDED_FREE_DISK_GB = 100
MIN_FREE_VRAM_FRACTION = 0.91


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True, help="Physical ids, for example 2,3")
    parser.add_argument("--calibration", type=Path, required=True)
    return parser.parse_args()


def abort(problems: list[str]) -> None:
    sys.stdout.flush()
    print("\nROUND 8 PREFLIGHT FAILED:", file=sys.stderr)
    for problem in problems:
        print(f"  - {problem}", file=sys.stderr)
    print("\nFix these before starting the long campaign.", file=sys.stderr)
    raise SystemExit(1)


def version_tuple(raw: str) -> tuple[int, ...]:
    """Parse the numeric release prefix without adding a preflight dependency."""
    match = re.match(r"^(\d+(?:\.\d+)*)", raw)
    return tuple(int(piece) for piece in match.group(1).split(".")) if match else ()


def check_packages(problems: list[str]) -> None:
    for package, expected in EXACT_VERSIONS.items():
        try:
            installed = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            problems.append(
                f"{package} is missing (run: python -m pip install -e '.[round8]')"
            )
            continue
        if version_tuple(installed) != version_tuple(expected):
            problems.append(f"{package}=={installed}, expected exactly {expected}")
        else:
            print(f"  {package}=={installed}")

    check = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if check.returncode:
        problems.append("pip dependency check failed:\n      " + check.stdout.strip())
    else:
        print("  pip dependency graph: consistent")


def check_apis(problems: list[str]) -> None:
    try:
        from gptqmodel import GPTQConfig, GPTQModel

        GPTQConfig(
            bits=3,
            group_size=128,
            sym=True,
            desc_act=False,
            act_group_aware=True,
            dynamic={
                "-:.*\\.linear_attn\\..*": {},
                "-:.*\\.self_attn\\..*": {},
            },
            device="cuda:0",
        )
        for method in ("load",):
            if not callable(getattr(GPTQModel, method, None)):
                raise TypeError(f"GPTQModel.{method} is unavailable")
        print("  GPTQModel Round 8 configuration API: compatible")
    except Exception as exc:  # noqa: BLE001 - surface third-party import/API failures
        problems.append(f"GPTQModel import/configuration smoke check failed: {exc!r}")

    try:
        from vllm import SamplingParams

        SamplingParams(max_tokens=1, allowed_token_ids=[0])
        print("  vLLM allowed-token vocabulary API: compatible")
    except Exception as exc:  # noqa: BLE001
        problems.append(
            f"vLLM import/vocabulary API smoke check failed: {exc!r}"
        )


def parse_gpu_ids(raw: str, problems: list[str]) -> list[int]:
    pieces = raw.split(",")
    if not pieces or any(not piece.isdigit() for piece in pieces):
        problems.append(f"invalid --gpus value {raw!r}; expected comma-separated ids")
        return []
    ids = [int(piece) for piece in pieces]
    if len(ids) != len(set(ids)):
        problems.append(f"duplicate GPU id in {raw!r}")
    return ids


def check_cuda(gpu_ids: list[int], problems: list[str]) -> None:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        problems.append(f"Torch import failed: {exc!r}")
        return

    if not torch.cuda.is_available():
        problems.append("torch.cuda.is_available() is false")
        return
    count = torch.cuda.device_count()
    for gpu_id in gpu_ids:
        if gpu_id >= count:
            problems.append(f"physical GPU {gpu_id} does not exist (visible count: {count})")
            continue
        props = torch.cuda.get_device_properties(gpu_id)
        free, total = torch.cuda.mem_get_info(gpu_id)
        free_fraction = free / total
        print(
            f"  GPU {gpu_id}: {props.name}, sm_{props.major}{props.minor}, "
            f"{free / 1e9:.1f}/{total / 1e9:.1f} GB free"
        )
        if props.major < 8:
            problems.append(f"GPU {gpu_id} has unsupported compute capability")
        if free_fraction < MIN_FREE_VRAM_FRACTION:
            problems.append(
                f"GPU {gpu_id} is not idle enough for vLLM: "
                f"{free_fraction:.0%} free, need at least {MIN_FREE_VRAM_FRACTION:.0%}"
            )
    if not torch.cuda.is_bf16_supported():
        problems.append("selected CUDA environment does not support BF16")

    compiler = shutil.which("nvcc")
    if compiler:
        print(f"  CUDA JIT compiler: {compiler}")
    else:
        print("  WARNING: nvcc not found; GPTQModel may select a compiler-free fallback kernel")
    if not shutil.which("ninja"):
        problems.append("ninja executable is missing (required by GPTQModel JIT kernels)")


def check_calibration(path: Path, problems: list[str]) -> None:
    if not path.is_file():
        problems.append(f"calibration file does not exist: {path}")
        return
    usable: set[str] = set()
    malformed = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            completion = str(row.get("completion") or row.get("response") or "").strip()
            problem = str(row.get("problem") or "").strip()
            if (
                problem
                and completion
                and row.get("correct") is not False
                and row.get("finished") is not False
            ):
                usable.add(hashlib.sha256((problem + "\0" + completion).encode()).hexdigest())
    if len(usable) < 128:
        problems.append(f"only {len(usable)} usable unique calibration traces; need 128")
    else:
        print(f"  calibration: {len(usable)} usable unique traces ({malformed} malformed)")


def check_disk(problems: list[str]) -> None:
    free_gb = shutil.disk_usage(Path.cwd()).free / 1e9
    print(f"  workspace disk: {free_gb:.1f} GB free")
    if free_gb < MIN_FREE_DISK_GB:
        problems.append(
            f"only {free_gb:.1f} GB disk free; Round 8 needs at least {MIN_FREE_DISK_GB} GB"
        )
    elif free_gb < RECOMMENDED_FREE_DISK_GB:
        print(
            f"  WARNING: below the recommended {RECOMMENDED_FREE_DISK_GB} GB; "
            "watch checkpoint usage"
        )


def main() -> None:
    args = parse_args()
    problems: list[str] = []
    print("ROUND 8 PREFLIGHT")
    gpu_ids = parse_gpu_ids(args.gpus, problems)
    check_packages(problems)
    check_apis(problems)
    check_cuda(gpu_ids, problems)
    check_calibration(args.calibration, problems)
    check_disk(problems)
    if problems:
        abort(problems)
    print("ROUND 8 PREFLIGHT PASSED\n")


if __name__ == "__main__":
    main()
