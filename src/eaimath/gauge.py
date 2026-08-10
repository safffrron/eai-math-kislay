"""Exact MLP gauge transformations used as quantization preconditioners.

For a gated MLP ``down(silu(gate(x)) * up(x))``, every intermediate channel has
an exact positive scaling symmetry: multiply one row of ``up`` by ``c`` and the
matching column of ``down`` by ``1/c``. Gauge fixing chooses ``c`` so the two
channel norms are balanced before low-bit compression. The factors are fused
into the weights, so neither the compact artifact nor inference stores them.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def balance_up_down(
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    min_scale: float = 1 / 16,
    max_scale: float = 16,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Return a function-equivalent, norm-balanced pair of MLP weights."""
    if up.ndim != 2 or down.ndim != 2 or up.shape[0] != down.shape[1]:
        raise ValueError(f"incompatible up/down shapes: {tuple(up.shape)}, {tuple(down.shape)}")
    up32 = up.float()
    down32 = down.float()
    up_rms = up32.square().mean(dim=1).sqrt().clamp_min(1e-12)
    down_rms = down32.square().mean(dim=0).sqrt().clamp_min(1e-12)
    scale = torch.sqrt(down_rms / up_rms).clamp(min_scale, max_scale)
    balanced_up = up32 * scale[:, None]
    balanced_down = down32 / scale[None, :]
    before_ratio = torch.maximum(up_rms / down_rms, down_rms / up_rms)
    after_up = balanced_up.square().mean(dim=1).sqrt().clamp_min(1e-12)
    after_down = balanced_down.square().mean(dim=0).sqrt().clamp_min(1e-12)
    after_ratio = torch.maximum(after_up / after_down, after_down / after_up)
    quantiles = torch.tensor([0.01, 0.5, 0.99], device=scale.device)
    scale_quantiles = torch.quantile(scale, quantiles).cpu().tolist()
    report = {
        "channels": scale.numel(),
        "scale_min": float(scale.min()),
        "scale_p01": scale_quantiles[0],
        "scale_median": scale_quantiles[1],
        "scale_p99": scale_quantiles[2],
        "scale_max": float(scale.max()),
        "mean_norm_ratio_before": float(before_ratio.mean()),
        "mean_norm_ratio_after": float(after_ratio.mean()),
        "clamped_low": int((scale == min_scale).sum()),
        "clamped_high": int((scale == max_scale).sum()),
        "payload_bytes": 0,
    }
    return balanced_up.to(up.dtype), balanced_down.to(down.dtype), report


def gated_mlp_output(
    inputs: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    return (F.silu(inputs @ gate.T) * (inputs @ up.T)) @ down.T


def apply_mlp_gauge(
    model: torch.nn.Module,
    *,
    device: str,
    verification_vectors: int = 2,
    seed: int = 6013,
) -> dict[str, Any]:
    """Fuse the exact up/down gauge into every dense text MLP in ``model``."""
    rows = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    with torch.no_grad():
        for name, module in model.named_modules():
            if "visual" in name or "mtp" in name:
                continue
            if not all(hasattr(module, attr) for attr in ("gate_proj", "up_proj", "down_proj")):
                continue
            gate_param = module.gate_proj.weight
            up_param = module.up_proj.weight
            down_param = module.down_proj.weight
            gate = gate_param.detach().to(device)
            up = up_param.detach().to(device)
            down = down_param.detach().to(device)
            inputs = torch.randn(
                verification_vectors,
                up.shape[1],
                generator=generator,
                dtype=torch.float32,
            ).to(device=device, dtype=up.dtype)
            before = gated_mlp_output(inputs, gate, up, down).float()
            balanced_up, balanced_down, report = balance_up_down(up, down)
            after = gated_mlp_output(inputs, gate, balanced_up, balanced_down).float()
            denominator = before.square().sum().sqrt().clamp_min(1e-12)
            report.update(
                {
                    "module": name,
                    "up_shape": list(up.shape),
                    "down_shape": list(down.shape),
                    "verification_relative_l2": float(
                        (before - after).square().sum().sqrt() / denominator
                    ),
                    "verification_max_abs": float((before - after).abs().max()),
                }
            )
            up_param.copy_(balanced_up.to(up_param.device, dtype=up_param.dtype))
            down_param.copy_(balanced_down.to(down_param.device, dtype=down_param.dtype))
            if getattr(module.up_proj, "bias", None) is not None:
                bias = module.up_proj.bias
                # Qwen uses bias-free MLPs, but preserve the symmetry for any
                # compatible checkpoint that does carry an up-projection bias.
                up_rms = up.float().square().mean(dim=1).sqrt().clamp_min(1e-12)
                down_rms = down.float().square().mean(dim=0).sqrt().clamp_min(1e-12)
                scale = torch.sqrt(down_rms / up_rms).clamp(1 / 16, 16)
                bias.mul_(scale.to(bias.device, dtype=bias.dtype))
            rows.append(report)

    if not rows:
        raise RuntimeError("no dense gate/up/down MLP modules were found")
    squared = sum(row["verification_relative_l2"] ** 2 for row in rows)
    return {
        "format": "eaimath-mlp-gauge-v1",
        "method": "exact positive up/down channel gauge balancing",
        "modules": len(rows),
        "payload_bytes": 0,
        "rms_verification_relative_l2": math.sqrt(squared / len(rows)),
        "max_verification_relative_l2": max(
            row["verification_relative_l2"] for row in rows
        ),
        "rows": rows,
    }
