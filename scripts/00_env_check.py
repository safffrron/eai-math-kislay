#!/usr/bin/env python3
"""Verify the environment before downloading 9 GB of weights.

Checks versions, GPU capability and disk. Fails loudly on the things that are
known to break Qwen3.5 (transformers < 5, no bf16 support) rather than letting
them surface as a confusing error mid-download.
"""

from __future__ import annotations

import shutil
import sys

MIN_TRANSFORMERS = (5, 0)


def _version_tuple(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in version.split(".")[:3]:
        digits = "".join(c for c in chunk if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def main() -> int:
    problems: list[str] = []
    print(f"python              {sys.version.split()[0]}")

    try:
        import torch
    except ImportError:
        print("torch               NOT INSTALLED")
        return 1

    print(f"torch               {torch.__version__}")
    print(f"cuda available      {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"cuda version        {torch.version.cuda}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            total_gb = props.total_memory / 1e9
            capability = f"sm_{props.major}{props.minor}"
            print(f"  gpu {i}             {props.name}  {total_gb:.1f} GB  {capability}")
            if props.major < 8:
                problems.append(f"gpu {i} is pre-Ampere ({capability}); bf16 will be slow")
        if not torch.cuda.is_bf16_supported():
            problems.append("bf16 not supported on this GPU")
    else:
        problems.append("no CUDA device visible — everything below will run on CPU")

    try:
        import transformers

        print(f"transformers        {transformers.__version__}")
        if _version_tuple(transformers.__version__) < MIN_TRANSFORMERS:
            problems.append(
                f"transformers {transformers.__version__} is too old for the qwen3_5 "
                f"architecture; need >= {'.'.join(map(str, MIN_TRANSFORMERS))}"
            )
    except ImportError:
        problems.append("transformers not installed")

    for module, label in (
        ("datasets", "datasets"),
        ("accelerate", "accelerate"),
        ("math_verify", "math-verify"),
    ):
        try:
            imported = __import__(module)
            print(f"{label:<20}{getattr(imported, '__version__', 'ok')}")
        except ImportError:
            problems.append(f"{label} not installed")

    free_gb = shutil.disk_usage(".").free / 1e9
    print(f"free disk           {free_gb:.1f} GB")
    if free_gb < 40:
        problems.append(f"only {free_gb:.1f} GB free; want >= 40 GB for weights + caches")

    print()
    if problems:
        print("PROBLEMS:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print("environment OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
