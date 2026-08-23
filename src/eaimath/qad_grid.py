"""Exact-grid, matrix-wise QAD primitives for the Round-28 campaign.

The optimizer carries one floating code field at a time, but every forward
value is obtained from rounded/clamped codes and the exact GPTQ scale/zero
map.  Only the realized integer codes and optional FP16 scales are returned.
No shadow weight or optimizer state is part of the physical artifact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn.utils import parametrize

from .code_qat import _decode_entry
from .pack import pack_bits


class FourierRound(torch.autograd.Function):
    """Hard rounding with the bounded one-harmonic StableQAT surrogate.

    The forward is ordinary round.  The backward implements the published
    one-harmonic discrete-Fourier family with amplitude 0.21.  It is an
    independent mathematical port, not vendored StableQAT source.
    """

    @staticmethod
    def forward(ctx, value: torch.Tensor, amplitude: float) -> torch.Tensor:
        rounded = value.round()
        ctx.save_for_backward(value, rounded)
        ctx.amplitude = float(amplitude)
        return rounded

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        value, rounded = ctx.saved_tensors
        coefficient = ctx.amplitude * math.sqrt(2.0) * math.pi
        denominator = 1.0 + coefficient * torch.cos(math.pi * (value + rounded))
        # amplitude=.21 keeps the analytical denominator positive.  The clamp
        # is only a finite-precision guard and is never active in normal use.
        factor = 2.0 / denominator.clamp_min(1e-4) - 1.0
        return gradient * factor, None


def hard_codes(latent: torch.Tensor, maximum: int, estimator: str) -> torch.Tensor:
    clipped = latent.clamp(0, maximum)
    if estimator == "ste":
        rounded = clipped.round()
        return clipped + (rounded - clipped).detach()
    if estimator == "fourier":
        return FourierRound.apply(clipped, 0.21)
    if estimator == "none":
        return clipped.round()
    raise ValueError(f"unknown rounding estimator: {estimator}")


def normalize_importance(value: torch.Tensor | None, length: int) -> torch.Tensor:
    if value is None or value.numel() != length:
        return torch.ones(length, dtype=torch.float32)
    result = value.detach().float().cpu().clamp_min(0)
    positive = result[result > 0]
    if not positive.numel():
        return torch.ones(length, dtype=torch.float32)
    # Prevent a handful of Fisher spikes from turning a whole-matrix objective
    # into a single-coordinate lookup while preserving meaningful ordering.
    ceiling = torch.quantile(positive, 0.995)
    result.clamp_(max=float(ceiling))
    return result / result.mean().clamp_min(1e-12)


@dataclass
class GridResult:
    packed: torch.Tensor
    scale: torch.Tensor
    report: dict[str, Any]


class FullGridCodes(nn.Module):
    """A trainable code value for every deployed GPTQ weight."""

    def __init__(self, entry: dict[str, Any], *, estimator: str, device: torch.device) -> None:
        super().__init__()
        codes, scales, zeros, g_idx = _decode_entry(entry)
        self.latent = nn.Parameter(codes.T.to(device=device, dtype=torch.bfloat16))
        # The baseline remains on CPU and is not a persistent buffer; this
        # avoids spending another 3.5 GB of VRAM merely to enforce/report code
        # mobility. The physical code range already bounds every update.
        self.base_codes_cpu = codes.T.contiguous()
        self.register_buffer("scales", scales.to(device), persistent=False)
        self.register_buffer("zeros", zeros.to(device), persistent=False)
        self.register_buffer("g_idx", g_idx.to(device), persistent=False)
        self.maximum = 2 ** int(entry["bits"]) - 1
        self.estimator = estimator

    def forward(self, original: torch.Tensor) -> torch.Tensor:
        codes = hard_codes(self.latent, self.maximum, self.estimator)
        scale_rows = self.scales.index_select(0, self.g_idx).T
        zero_rows = self.zeros.index_select(0, self.g_idx).T
        hard_value = ((codes.to(scale_rows.dtype) - zero_rows.to(scale_rows.dtype)) * scale_rows).to(
            original.dtype
        )
        # hard_codes already provides the selected surrogate derivative while
        # keeping this forward equal to the physical decoder.
        return hard_value

    @torch.no_grad()
    def physical_codes(self) -> torch.Tensor:
        return self.latent.round().clamp(0, self.maximum).to(torch.uint8).cpu()


@dataclass
class RegisteredFullGrid:
    state_name: str
    module: FullGridCodes


def register_full_grids(
    model: nn.Module, payload: dict[str, Any], *, estimator: str
) -> list[RegisteredFullGrid]:
    if estimator not in {"ste", "fourier"}:
        raise ValueError("full-grid estimator must be ste or fourier")
    named = dict(model.named_modules())
    rows = []
    for name, entry in payload["state_dict"].items():
        if entry.get("kind") != "gptq_codes":
            continue
        module_name = name.removesuffix(".weight")
        target = named.get(module_name)
        if not isinstance(target, nn.Linear):
            raise TypeError(f"{module_name} is not a Linear module")
        grid = FullGridCodes(entry, estimator=estimator, device=target.weight.device)
        parametrize.register_parametrization(target, "weight", grid, unsafe=True)
        if not torch.equal(target.weight.detach(), target.parametrizations.weight.original.detach()):
            raise RuntimeError(f"full-grid step-zero identity failed: {name}")
        rows.append(RegisteredFullGrid(name, grid))
    if not rows:
        raise RuntimeError("artifact contains no GPTQ grids")
    return rows


@torch.no_grad()
def materialize_full_grids(
    payload: dict[str, Any], rows: list[RegisteredFullGrid]
) -> dict[str, int | float]:
    changed = weights = absolute_steps = 0
    maximum = 0
    for row in rows:
        entry = payload["state_dict"][row.state_name]
        codes = row.module.physical_codes()
        base = row.module.base_codes_cpu
        delta = (codes.to(torch.int16) - base.to(torch.int16)).abs()
        changed += int(delta.ne(0).sum())
        weights += int(delta.numel())
        absolute_steps += int(delta.sum())
        maximum = max(maximum, int(delta.max()) if delta.numel() else 0)
        entry["packed"] = torch.from_numpy(
            pack_bits(codes.T.numpy().astype("uint32"), int(entry["bits"]))
        )
    return {
        "tensors": len(rows),
        "weights": weights,
        "changed_codes": changed,
        "changed_fraction": changed / max(weights, 1),
        "absolute_code_steps": absolute_steps,
        "max_code_step": maximum,
    }


def optimize_entry(
    entry: dict[str, Any],
    target_weight: torch.Tensor,
    *,
    input_importance: torch.Tensor | None,
    output_importance: torch.Tensor | None,
    mode: str,
    steps: int,
    learning_rate: float,
    scale_learning_rate: float,
    radius: int,
    device: torch.device,
) -> GridResult:
    """Optimize one GPTQ entry and return an exact, serializable realization."""
    if mode not in {"scale", "ste", "fourier", "fourier_scale"}:
        raise ValueError(f"unsupported grid-QAD mode: {mode}")
    if steps < 1 or learning_rate <= 0 or scale_learning_rate <= 0 or radius < 1:
        raise ValueError("invalid grid-QAD optimization settings")
    codes_cpu, scales_cpu, zeros_cpu, g_idx_cpu = _decode_entry(entry)
    in_features, out_features = codes_cpu.shape
    if tuple(target_weight.shape) != (out_features, in_features):
        raise ValueError(
            f"target shape {tuple(target_weight.shape)} does not match "
            f"artifact code shape {(in_features, out_features)}"
        )

    base_codes = codes_cpu.to(device=device, dtype=torch.float32)
    base_scales = scales_cpu.to(device=device, dtype=torch.float32)
    zeros = zeros_cpu.to(device=device, dtype=torch.float32)
    g_idx = g_idx_cpu.to(device=device, dtype=torch.long)
    target = target_weight.detach().to(device=device, dtype=torch.float32).T.contiguous()
    input_weight = normalize_importance(input_importance, in_features).to(device)[:, None]
    output_weight = normalize_importance(output_importance, out_features).to(device)[None, :]
    importance = input_weight * output_weight
    maximum = 2 ** int(entry["bits"]) - 1
    train_codes = mode != "scale"
    train_scales = mode in {"scale", "fourier_scale"}
    estimator = "fourier" if mode.startswith("fourier") else "ste"

    latent = torch.nn.Parameter(base_codes.clone(), requires_grad=train_codes)
    log_multiplier = torch.nn.Parameter(
        torch.zeros_like(base_scales), requires_grad=train_scales
    )
    parameters = []
    if train_codes:
        parameters.append({"params": [latent], "lr": learning_rate})
    if train_scales:
        parameters.append({"params": [log_multiplier], "lr": scale_learning_rate})
    optimizer = torch.optim.AdamW(parameters, weight_decay=0.0)

    def realize(training: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if train_codes:
            code_value = hard_codes(latent, maximum, estimator if training else "none")
        else:
            code_value = base_codes
        multiplier = log_multiplier.clamp(math.log(0.75), math.log(1.25)).exp()
        scale_value = base_scales * multiplier if train_scales else base_scales
        scale_rows = scale_value.index_select(0, g_idx)
        zero_rows = zeros.index_select(0, g_idx)
        decoded = (code_value - zero_rows) * scale_rows
        return code_value, scale_value, decoded

    with torch.no_grad():
        _codes, _scales, initial = realize(False)
        initial_loss = float(((initial - target).square() * importance).mean())
    best_loss = initial_loss
    best_step = 0
    best_codes = base_codes.detach().cpu().to(torch.uint8)
    best_scales = scales_cpu.detach().clone()
    history = []
    for step in range(1, steps + 1):
        _codes, _scales, decoded = realize(True)
        distortion = ((decoded - target).square() * importance).mean()
        # A tiny mobility cost makes equal-distortion solutions prefer fewer
        # code transitions. It is training-only and does not hide artifact bytes.
        mobility = (latent - base_codes).square().mean() if train_codes else distortion * 0
        loss = distortion + mobility * (initial_loss * 1e-4)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [group for item in parameters for group in item["params"]], 2.0
        )
        optimizer.step()
        if train_codes:
            with torch.no_grad():
                latent.clamp_(base_codes - radius, base_codes + radius)
                latent.clamp_(0, maximum)
        with torch.no_grad():
            realized_codes, realized_scales, realized = realize(False)
            validation = float(((realized - target).square() * importance).mean())
            if validation < best_loss:
                best_loss = validation
                best_step = step
                best_codes = realized_codes.cpu().to(torch.uint8)
                best_scales = realized_scales.cpu().to(scales_cpu.dtype)
        if step in {1, steps} or step % max(steps // 4, 1) == 0:
            history.append({"step": step, "hard_weighted_mse": validation})

    changed = best_codes.ne(codes_cpu).sum().item()
    scale_delta = (best_scales.float() - scales_cpu.float()).abs()
    packed = torch.from_numpy(
        pack_bits(best_codes.numpy().astype("uint32"), int(entry["bits"]))
    )
    return GridResult(
        packed=packed,
        scale=best_scales,
        report={
            "mode": mode,
            "bits": int(entry["bits"]),
            "weights": int(best_codes.numel()),
            "changed_codes": int(changed),
            "changed_fraction": changed / max(best_codes.numel(), 1),
            "changed_scales": int(scale_delta.ne(0).sum()),
            "max_abs_scale_delta": float(scale_delta.max()) if scale_delta.numel() else 0.0,
            "initial_weighted_mse": initial_loss,
            "selected_weighted_mse": best_loss,
            "relative_mse_reduction": (initial_loss - best_loss) / max(initial_loss, 1e-30),
            "selected_step": best_step,
            "history": history,
        },
    )
