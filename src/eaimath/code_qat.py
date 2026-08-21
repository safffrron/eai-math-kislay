"""Direct optimization of the integer codes in a physical GPTQ artifact.

The central constraint is that the forward pass and the serialized candidate
must use the same realized code map.  A small low-rank field proposes bounded
integer shifts, but the model always sees rounded/clamped codes through a
straight-through estimator.  At the end, only those integer codes are written
back; the proposal parameters are discarded and cost no submission bytes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from .artifact_refine import component, profile_matches
from .pack import pack_bits, unpack_bits


def _decode_entry(entry: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return compact codes, scales, zeros and input->group indices."""
    if entry.get("kind") != "gptq_codes":
        raise ValueError(f"direct code QAT requires gptq_codes, got {entry.get('kind')!r}")
    in_features, out_features = map(int, entry["code_shape"])
    count = in_features * out_features
    raw = unpack_bits(entry["packed"].numpy(), int(entry["bits"]), count)
    codes = torch.from_numpy(raw.astype(np.uint8)).reshape(in_features, out_features)
    # Preserve the stored scale dtype.  The artifact decoder multiplies in
    # that dtype before casting to BF16; changing FP16 scales to BF16 first can
    # silently move an otherwise unchanged code map.
    scales = entry["scale"].detach()
    if entry.get("g_idx") is None:
        g_idx = torch.div(
            torch.arange(in_features, dtype=torch.int64),
            int(entry["group"]),
            rounding_mode="floor",
        ).clamp_max(scales.shape[0] - 1)
    else:
        g_idx = entry["g_idx"].long()
    if entry.get("zero_value") is not None:
        zeros = torch.full(scales.shape, int(entry["zero_value"]), dtype=torch.int16)
    else:
        zero_shape = tuple(entry["zero_shape"])
        zero_count = int(np.prod(zero_shape))
        raw_zero = unpack_bits(entry["zero_packed"].numpy(), int(entry["bits"]), zero_count)
        zeros = torch.from_numpy(raw_zero.astype(np.int16)).reshape(zero_shape)
    return codes, scales, zeros, g_idx


class GPTQCodeShift(nn.Module):
    """Low-rank proposal whose forward value is an exact bounded code map."""

    def __init__(
        self,
        entry: dict[str, Any],
        *,
        rank: int,
        radius: int,
        seed: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        if rank < 1 or radius < 1:
            raise ValueError("rank and radius must be positive")
        codes, scales, zeros, g_idx = _decode_entry(entry)
        in_features, out_features = codes.shape
        generator = torch.Generator().manual_seed(seed)
        left = torch.empty(out_features, rank, dtype=torch.float32).normal_(
            mean=0.0, std=rank**-0.5, generator=generator
        )
        right = torch.zeros(rank, in_features, dtype=torch.float32)
        # B=0 guarantees the first forward is bit-identical to the artifact;
        # only B receives a gradient initially, then both factors learn.
        # Proposal/optimizer state stays FP32; only the realized physical codes
        # and model forward value are low precision.  BF16 Adam moments are too
        # coarse around the ±0.5 boundary this experiment is trying to cross.
        self.left = nn.Parameter(left.to(device=device))
        self.right = nn.Parameter(right.to(device=device))
        self.register_buffer("base_codes", codes.to(device), persistent=False)
        self.register_buffer("scales", scales.to(device), persistent=False)
        self.register_buffer("zeros", zeros.to(device), persistent=False)
        self.register_buffer("g_idx", g_idx.to(device), persistent=False)
        self.rank = rank
        self.radius = radius
        self.max_code = 2 ** int(entry["bits"]) - 1

    def soft_shift(self) -> torch.Tensor:
        # One random factor and one zero factor preserve the exact initial code
        # map while giving the second factor O(1) geometry.  This scale is
        # intentional: sub-grid 1e-3 proposals repeated the erased-update
        # failure in R21, whereas a proposal must cross ±0.5 to change a code.
        proposal = self.left @ self.right
        return self.radius * torch.tanh(proposal)

    def realized_codes(self) -> torch.Tensor:
        desired = self.base_codes.T.to(torch.bfloat16) + self.soft_shift()
        return torch.round(desired).clamp(0, self.max_code)

    def forward(self, _original: torch.Tensor) -> torch.Tensor:
        desired = self.base_codes.T.to(torch.bfloat16) + self.soft_shift()
        hard = torch.round(desired).clamp(0, self.max_code)
        scale_rows = self.scales.index_select(0, self.g_idx).T
        zero_rows = self.zeros.index_select(0, self.g_idx).T
        # Forward value follows the physical decoder exactly.  The float32
        # surrogate supplies a gradient without changing that hard value.
        hard_value = ((hard.to(scale_rows.dtype) - zero_rows.to(scale_rows.dtype)) * scale_rows).to(
            _original.dtype
        )
        soft_value = (
            (desired.float() - zero_rows.float()) * scale_rows.float()
        ).to(_original.dtype)
        return soft_value + (hard_value - soft_value).detach()

    @torch.no_grad()
    def packed_codes(self, bits: int) -> tuple[torch.Tensor, dict[str, int | float]]:
        codes = self.realized_codes().T.to(torch.uint8).cpu()
        base = self.base_codes.cpu()
        changed = codes.ne(base)
        absolute_steps = (codes.to(torch.int16) - base.to(torch.int16)).abs()
        packed = torch.from_numpy(pack_bits(codes.numpy().astype(np.uint32), bits))
        return packed, {
            "weights": codes.numel(),
            "changed_codes": int(changed.sum()),
            "absolute_code_steps": int(absolute_steps.sum()),
            "max_code_step": int(absolute_steps.max()) if absolute_steps.numel() else 0,
        }


@dataclass
class RegisteredCodeShift:
    state_name: str
    component: str
    parametrization: GPTQCodeShift


def _name_seed(seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{seed}\0{name}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**31)


def register_code_shifts(
    model: nn.Module,
    payload: dict[str, Any],
    *,
    profile: str,
    rank: int,
    radius: int,
    seed: int,
) -> list[RegisteredCodeShift]:
    """Attach code-space STE parametrizations to every matching GPTQ linear."""
    named_modules = dict(model.named_modules())
    registered: list[RegisteredCodeShift] = []
    for state_name, entry in payload["state_dict"].items():
        if entry.get("kind") != "gptq_codes" or not profile_matches(state_name, profile):
            continue
        module_name = state_name.removesuffix(".weight")
        module = named_modules.get(module_name)
        if not isinstance(module, nn.Linear):
            raise TypeError(f"{module_name} is {type(module).__name__}, expected nn.Linear")
        shift = GPTQCodeShift(
            entry,
            rank=rank,
            radius=radius,
            seed=_name_seed(seed, state_name),
            device=module.weight.device,
        )
        parametrize.register_parametrization(module, "weight", shift, unsafe=True)
        if not torch.equal(
            module.weight.detach(), module.parametrizations.weight.original.detach()
        ):
            raise RuntimeError(
                f"initial code-QAT forward is not bit-identical to restored weight: {state_name}"
            )
        registered.append(
            RegisteredCodeShift(state_name, component(state_name) or "other", shift)
        )
    if not registered:
        raise RuntimeError(f"profile {profile!r} matched no physical GPTQ entries")
    return registered


@torch.no_grad()
def materialize_codes(
    payload: dict[str, Any], registered: list[RegisteredCodeShift]
) -> dict[str, dict[str, int | float]]:
    """Write realized codes into the payload and return component accounting."""
    totals: dict[str, dict[str, int | float]] = {}
    for row in registered:
        entry = payload["state_dict"][row.state_name]
        packed, stats = row.parametrization.packed_codes(int(entry["bits"]))
        entry["packed"] = packed
        group = totals.setdefault(
            row.component,
            {"tensors": 0, "weights": 0, "changed_codes": 0, "absolute_code_steps": 0},
        )
        group["tensors"] = int(group["tensors"]) + 1
        for key in ("weights", "changed_codes", "absolute_code_steps"):
            group[key] = int(group[key]) + int(stats[key])
        group["max_code_step"] = max(int(group.get("max_code_step", 0)), int(stats["max_code_step"]))
    for group in totals.values():
        group["changed_fraction"] = int(group["changed_codes"]) / max(int(group["weights"]), 1)
    return totals
