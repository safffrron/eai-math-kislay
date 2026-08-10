#!/usr/bin/env python3
"""Smoke-test pinned GSQ low-bit primitives without changing the environment."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import py_compile
import subprocess
from pathlib import Path

import torch


PINNED_COMMIT = "03fc16484c369e3127225615d5e03e8d3a6043e3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(".round11/GSQ"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def load_class(path: Path, class_name: str):
    spec = importlib.util.spec_from_file_location(f"round11_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def smoke(quantizer_class, device: str, *, ternary: bool) -> dict:
    torch.manual_seed(6013)
    weight = torch.randn(4, 128, device=device, dtype=torch.bfloat16)
    scales = weight.abs().mean(dim=1, keepdim=True).float().clamp_min(1e-6)
    quantizer = quantizer_class(
        weight,
        scales,
        128,
        0.01,
        6,
        device,
        torch.bfloat16,
        torch.float32,
    )
    output = quantizer.forward(temperature=1.0, scale=100.0)
    loss = (output.float() - weight.float()).square().mean()
    loss.backward()
    hard, hard_scales = quantizer.get_hard_weights()
    unique_normalized = torch.unique(
        (hard.float() / hard_scales[:, quantizer.idx]).round()
    ).tolist()
    expected_max = 3 if ternary else 2
    if len(unique_normalized) > expected_max or not torch.isfinite(loss):
        raise RuntimeError(
            f"invalid {'ternary' if ternary else 'binary'} GSQ smoke result: "
            f"levels={unique_normalized}, loss={float(loss)}"
        )
    return {
        "loss": float(loss),
        "levels": unique_normalized,
        "gradient_finite": all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in quantizer.parameters()
        ),
    }


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    if not (source / ".git").is_dir():
        raise SystemExit(
            f"ABORT: pinned GSQ checkout missing at {source}. Run scripts/setup_round11.sh."
        )
    head = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    if head != PINNED_COMMIT:
        raise SystemExit(f"ABORT: GSQ source is {head}, expected {PINNED_COMMIT}")

    required = (
        source / "src/models/qwen35.py",
        source / "src/quantization/gumbel_quantizer_1bit.py",
        source / "src/quantization/gumbel_quantizer_ternary.py",
    )
    for path in required:
        if not path.is_file():
            raise SystemExit(f"ABORT: required GSQ source missing: {path}")
        py_compile.compile(str(path), doraise=True)
    wrapper_text = required[0].read_text()
    for token in ("linear_attn", "full_attention", "in_proj_qkv", "A_log", "dt_bias"):
        if token not in wrapper_text:
            raise SystemExit(f"ABORT: GSQ Qwen3.5 wrapper lacks expected token {token!r}")

    binary_class = load_class(required[1], "GumbelQuantizer1Bit")
    ternary_class = load_class(required[2], "GumbelQuantizerTernary")
    report = {
        "source": str(source),
        "commit": head,
        "torch": importlib.metadata.version("torch"),
        "transformers": importlib.metadata.version("transformers"),
        "vllm": importlib.metadata.version("vllm"),
        "device": args.device,
        "qwen35_wrapper_tokens_verified": True,
        "binary": smoke(binary_class, args.device, ternary=False),
        "ternary": smoke(ternary_class, args.device, ternary=True),
        "decision": (
            "GSQ low-bit autograd primitives and hybrid-Qwen wrapper source are compatible; "
            "full GSQ integration remains conditional on Round 11 cold-start quality."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print("GSQ SOURCE AUDIT PASSED")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
