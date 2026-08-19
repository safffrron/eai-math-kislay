"""Physical code-grid refinement helpers for the Bucket-B artifact."""

from __future__ import annotations

import copy
import math
import re
from typing import Any

import numpy as np
import torch

from .artifact import unpack_gptq_entry
from .pack import pack_bits, unpack_bits, unpack_tensor

MLP = re.compile(r"\.mlp\.")
GDN = re.compile(r"linear_attn")
FULL_ATTN = re.compile(r"self_attn")


def resolved_recipe_from_report(report: dict[str, Any]) -> str:
    """Recover the exact payload recipe from a physical artifact sidecar.

    Early Round-21 sidecars inherited the base report's recipe even though the
    payload recipe correctly included its refinement suffix.  The refinement
    fields are complete, so existing artifacts can be validated without being
    rebuilt or decompressed an extra time.
    """
    recipe = str(report.get("recipe") or "")
    refinement = report.get("refinement")
    if refinement == "frozen_grid_adapter_projection_v1":
        if "+grid-" in recipe:
            return recipe
        profile = report.get("refinement_profile")
        alpha = report.get("refinement_alpha")
        if not recipe or profile not in {"all", "attention", "gdn"} or alpha is None:
            raise ValueError("incomplete frozen-grid recipe metadata")
        return f"{recipe}+grid-{profile}-a{float(alpha):g}"
    if refinement == "dual_adaptive_codebook_v1":
        if "+aaac-" in recipe:
            return recipe
        mode = report.get("refinement_mode")
        if not recipe or mode not in {"activation", "weight"}:
            raise ValueError("incomplete adaptive-codebook recipe metadata")
        return f"{recipe}+aaac-gdn-{mode}"
    if refinement == "stochastic_grid_adapter_projection_v1":
        if "+stochastic-" in recipe:
            return recipe
        profile = report.get("refinement_profile")
        gain = report.get("refinement_gain")
        seed = report.get("refinement_seed")
        if not recipe or profile not in {"all", "attention", "gdn"} or gain is None or seed is None:
            raise ValueError("incomplete stochastic-grid recipe metadata")
        return f"{recipe}+stochastic-{profile}-g{float(gain):g}-s{int(seed)}"
    if not recipe:
        raise ValueError("artifact sidecar has no recipe")
    return recipe


def component(name: str) -> str | None:
    if MLP.search(name):
        return "mlp"
    if GDN.search(name):
        return "gdn"
    if FULL_ATTN.search(name):
        return "full_attn"
    return None


def profile_matches(name: str, profile: str) -> bool:
    value = component(name)
    if profile == "all":
        return value is not None
    if profile == "attention":
        return value in {"gdn", "full_attn"}
    if profile == "gdn":
        return value == "gdn"
    raise ValueError(f"unknown projection profile: {profile}")


def _gptq_codes_and_zeros(entry: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    in_features, out_features = tuple(entry["code_shape"])
    count = in_features * out_features
    codes = unpack_bits(entry["packed"].numpy(), entry["bits"], count)
    codes_tensor = torch.from_numpy(codes.astype(np.int64)).reshape(in_features, out_features)
    scales = entry["scale"].float()
    if entry.get("g_idx") is None:
        g_idx = torch.div(
            torch.arange(in_features, dtype=torch.int64),
            int(entry["group"]),
            rounding_mode="floor",
        ).clamp_max(scales.shape[0] - 1)
    else:
        g_idx = entry["g_idx"].long()
    if entry.get("zero_value") is not None:
        zeros = torch.full_like(scales, int(entry["zero_value"]), dtype=torch.int64)
    else:
        zero_shape = tuple(entry["zero_shape"])
        zero_count = int(np.prod(zero_shape))
        values = unpack_bits(entry["zero_packed"].numpy(), entry["bits"], zero_count)
        zeros = torch.from_numpy(values.astype(np.int64)).reshape(zero_shape)
    return codes_tensor, scales.index_select(0, g_idx), zeros.index_select(0, g_idx)


def project_gptq_entry(
    entry: dict[str, Any], adapted: torch.Tensor, alpha: float
) -> tuple[dict[str, Any], dict[str, float | int]]:
    base = unpack_gptq_entry(entry).float()
    target = base + alpha * (adapted.detach().float().cpu() - base)
    old_codes, scale_rows, zero_rows = _gptq_codes_and_zeros(entry)
    maxq = 2 ** int(entry["bits"]) - 1
    new_codes = torch.round(target.T / scale_rows.clamp_min(1e-12) + zero_rows).clamp(0, maxq)
    new_codes = new_codes.to(torch.int64)
    projected = (scale_rows * (new_codes - zero_rows).float()).T
    changed = new_codes.ne(old_codes)
    updated = copy.copy(entry)
    updated["packed"] = torch.from_numpy(
        pack_bits(new_codes.numpy().astype(np.uint32), int(entry["bits"]))
    )
    return updated, {
        "weights": int(new_codes.numel()),
        "changed_codes": int(changed.sum()),
        "target_delta_rmse": float((target - base).square().mean().sqrt()),
        "projection_rmse": float((target - projected).square().mean().sqrt()),
    }


def project_quant_entry(
    entry: dict[str, Any], adapted: torch.Tensor, alpha: float
) -> tuple[dict[str, Any], dict[str, float | int]]:
    base = unpack_tensor(entry).float()
    target = base + alpha * (adapted.detach().float().cpu() - base)
    bits, group = int(entry["bits"]), int(entry["group"])
    count = int(np.prod(entry["shape"]))
    old = unpack_bits(entry["packed"].numpy(), bits, count)
    old_codes = torch.from_numpy(old.astype(np.int64)).reshape(-1, group)
    scale = entry["scale"].float().reshape(-1, 1)
    scale = scale * math.ldexp(1.0, -int(entry.get("scale_exponent", 0)))
    flat = target.reshape(-1, group)
    if entry["symmetric"]:
        qmax = 2 ** (bits - 1) - 1
        new_codes = torch.round(flat / scale.clamp_min(1e-12)) + qmax + 1
        new_codes = new_codes.clamp(0, 2**bits - 1).to(torch.int64)
        projected = (new_codes - qmax - 1).float() * scale
    else:
        zero = entry["zero"].float().reshape(-1, 1)
        new_codes = (torch.round(flat / scale.clamp_min(1e-12)) + zero).clamp(0, 2**bits - 1)
        new_codes = new_codes.to(torch.int64)
        projected = (new_codes.float() - zero) * scale
    updated = copy.copy(entry)
    updated["packed"] = torch.from_numpy(pack_bits(new_codes.numpy().astype(np.uint32), bits))
    return updated, {
        "weights": int(new_codes.numel()),
        "changed_codes": int(new_codes.ne(old_codes).sum()),
        "target_delta_rmse": float((target - base).square().mean().sqrt()),
        "projection_rmse": float((target - projected.reshape_as(target)).square().mean().sqrt()),
    }


def project_entry(
    entry: dict[str, Any], adapted: torch.Tensor, alpha: float
) -> tuple[dict[str, Any], dict[str, float | int]]:
    if entry.get("kind") == "gptq_codes":
        return project_gptq_entry(entry, adapted, alpha)
    if entry.get("kind") == "quant":
        return project_quant_entry(entry, adapted, alpha)
    raise ValueError(f"entry kind cannot be grid-projected: {entry.get('kind')!r}")


def _stochastic_integer_round(desired: torch.Tensor, *, generator: torch.Generator) -> torch.Tensor:
    """Unbiased stochastic rounding to integers with a deterministic generator."""
    lower = torch.floor(desired)
    probability = desired - lower
    draw = torch.rand(desired.shape, generator=generator, dtype=torch.float32)
    return lower + draw.lt(probability)


def stochastic_project_gptq_entry(
    entry: dict[str, Any], adapted: torch.Tensor, alpha: float, seed: int
) -> tuple[dict[str, Any], dict[str, float | int]]:
    base = unpack_gptq_entry(entry).float()
    delta = adapted.detach().float().cpu() - base
    target = base + alpha * delta
    old_codes, scale_rows, zero_rows = _gptq_codes_and_zeros(entry)
    desired = old_codes.float() + alpha * delta.T / scale_rows.clamp_min(1e-12)
    generator = torch.Generator().manual_seed(seed)
    maxq = 2 ** int(entry["bits"]) - 1
    new_codes = _stochastic_integer_round(desired, generator=generator)
    new_codes = new_codes.clamp(0, maxq).to(torch.int64)
    projected = (scale_rows * (new_codes - zero_rows).float()).T
    changed = new_codes.ne(old_codes)
    updated = copy.copy(entry)
    updated["packed"] = torch.from_numpy(
        pack_bits(new_codes.numpy().astype(np.uint32), int(entry["bits"]))
    )
    return updated, {
        "weights": int(new_codes.numel()),
        "changed_codes": int(changed.sum()),
        "absolute_code_steps": int((new_codes - old_codes).abs().sum()),
        "target_delta_rmse": float((target - base).square().mean().sqrt()),
        "projection_rmse": float((target - projected).square().mean().sqrt()),
    }


def stochastic_project_quant_entry(
    entry: dict[str, Any], adapted: torch.Tensor, alpha: float, seed: int
) -> tuple[dict[str, Any], dict[str, float | int]]:
    base = unpack_tensor(entry).float()
    delta = adapted.detach().float().cpu() - base
    target = base + alpha * delta
    bits, group = int(entry["bits"]), int(entry["group"])
    count = int(np.prod(entry["shape"]))
    old = unpack_bits(entry["packed"].numpy(), bits, count)
    old_codes = torch.from_numpy(old.astype(np.int64)).reshape(-1, group)
    scale = entry["scale"].float().reshape(-1, 1)
    scale = scale * math.ldexp(1.0, -int(entry.get("scale_exponent", 0)))
    flat_delta = delta.reshape(-1, group)
    if entry["symmetric"]:
        qmax = 2 ** (bits - 1) - 1
        zero = qmax + 1
    else:
        zero = entry["zero"].float().reshape(-1, 1)
    desired = old_codes.float() + alpha * flat_delta / scale.clamp_min(1e-12)
    generator = torch.Generator().manual_seed(seed)
    new_codes = _stochastic_integer_round(desired, generator=generator)
    new_codes = new_codes.clamp(0, 2**bits - 1).to(torch.int64)
    projected = (new_codes.float() - zero) * scale
    changed = new_codes.ne(old_codes)
    updated = copy.copy(entry)
    updated["packed"] = torch.from_numpy(pack_bits(new_codes.numpy().astype(np.uint32), bits))
    return updated, {
        "weights": int(new_codes.numel()),
        "changed_codes": int(changed.sum()),
        "absolute_code_steps": int((new_codes - old_codes).abs().sum()),
        "target_delta_rmse": float((target - base).square().mean().sqrt()),
        "projection_rmse": float((target - projected.reshape_as(target)).square().mean().sqrt()),
    }


def stochastic_project_entry(
    entry: dict[str, Any], adapted: torch.Tensor, alpha: float, seed: int
) -> tuple[dict[str, Any], dict[str, float | int]]:
    """Stochastically preserve a sub-grid learned update in physical codes."""
    if entry.get("kind") == "gptq_codes":
        return stochastic_project_gptq_entry(entry, adapted, alpha, seed)
    if entry.get("kind") == "quant":
        return stochastic_project_quant_entry(entry, adapted, alpha, seed)
    raise ValueError(f"entry kind cannot be grid-projected: {entry.get('kind')!r}")
