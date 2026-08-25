"""Trainable, physically exact recovery maps for structured-axis artifacts.

Round 29 stores one coupled SwiGLU channel set in every MLP triplet.  This
module lets Round 30 optimize only those surviving channels while preserving
the exact zero structure outside the subnet.  Proposal parameters are training
state: only repacked four-bit values and their existing metadata are deployed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from .pack import pack_bits, pack_tensor, unpack_bits, unpack_tensor


def _decode(entry: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    if entry.get("kind") != "structured_axis":
        raise ValueError(f"expected structured_axis, got {entry.get('kind')!r}")
    shape = tuple(entry["selected_shape"])
    count = int(np.prod(shape))
    raw = unpack_bits(entry["packed"].numpy(), int(entry["bits"]), count)
    codes = torch.from_numpy(raw.astype(np.uint8)).reshape(shape)
    dense = {**entry, "kind": "quant", "shape": shape}
    values = unpack_tensor(dense)
    return codes, values


def _seed(seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{seed}\0{name}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**31)


class StructuredRecovery(nn.Module):
    """Low-rank exact-code or continuous proposal on a retained channel set."""

    def __init__(
        self,
        entry: dict[str, Any],
        *,
        mode: str,
        rank: int,
        radius: int,
        seed: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        if mode not in {"exact", "continuous"}:
            raise ValueError("structured recovery mode must be exact or continuous")
        if rank < 1 or radius < 1:
            raise ValueError("rank and radius must be positive")
        codes, values = _decode(entry)
        rows, columns = values.shape
        generator = torch.Generator().manual_seed(seed)
        left = torch.empty(rows, rank, dtype=torch.float32).normal_(
            mean=0.0, std=rank**-0.5, generator=generator
        )
        right = torch.zeros(rank, columns, dtype=torch.float32)
        self.left = nn.Parameter(left.to(device))
        self.right = nn.Parameter(right.to(device))
        self.register_buffer("base_codes", codes.to(device), persistent=False)
        self.register_buffer("base_values", values.to(device), persistent=False)
        self.register_buffer("indices", entry["indices"].long().to(device), persistent=False)
        self.mode = mode
        self.axis = int(entry["axis"])
        self.full_shape = tuple(entry["full_shape"])
        self.group = int(entry["group"])
        self.maximum = 2 ** int(entry["bits"]) - 1
        self.radius = radius
        self.bits = int(entry["bits"])
        self.symmetric = bool(entry["symmetric"])
        scale = entry["scale"].detach().to(device)
        exponent = int(entry.get("scale_exponent", 0))
        self.register_buffer(
            "scales", scale.float().mul_(2.0 ** (-exponent)).reshape(-1, 1), persistent=False
        )

    def proposal(self) -> torch.Tensor:
        return self.left @ self.right

    def selected_weight(self, *, physical: bool) -> torch.Tensor:
        proposal = self.proposal()
        if self.mode == "continuous":
            return self.base_values.float() + proposal
        desired = self.base_codes.float() + self.radius * torch.tanh(proposal)
        hard = desired.round().clamp(0, self.maximum)
        if self.symmetric:
            zero = 2 ** (self.bits - 1)
            hard_value = (hard.reshape(-1, self.group) - zero) * self.scales
            soft_value = (desired.reshape(-1, self.group) - zero) * self.scales
        else:
            raise ValueError("Round-30 structured QAD requires symmetric entries")
        hard_value = hard_value.reshape(self.base_values.shape)
        if physical:
            return hard_value
        soft_value = soft_value.reshape(self.base_values.shape)
        return soft_value + (hard_value - soft_value).detach()

    def forward(self, original: torch.Tensor) -> torch.Tensor:
        selected = self.selected_weight(physical=False).to(original.dtype)
        value = torch.zeros(self.full_shape, dtype=original.dtype, device=original.device)
        return torch.index_copy(value, self.axis, self.indices, selected)

    @torch.no_grad()
    def exact_codes(self) -> torch.Tensor:
        desired = self.base_codes.float() + self.radius * torch.tanh(self.proposal())
        return desired.round().clamp(0, self.maximum).to(torch.uint8)


@dataclass
class RegisteredStructuredRecovery:
    state_name: str
    module: StructuredRecovery


def register_structured_recovery(
    model: nn.Module,
    payload: dict[str, Any],
    *,
    mode: str,
    rank: int,
    radius: int,
    seed: int,
) -> list[RegisteredStructuredRecovery]:
    named = dict(model.named_modules())
    rows: list[RegisteredStructuredRecovery] = []
    for state_name, entry in payload["state_dict"].items():
        if entry.get("kind") != "structured_axis":
            continue
        module_name = state_name.removesuffix(".weight")
        target = named.get(module_name)
        if not isinstance(target, nn.Linear):
            raise TypeError(f"{module_name} is not an nn.Linear")
        recovery = StructuredRecovery(
            entry,
            mode=mode,
            rank=rank,
            radius=radius,
            seed=_seed(seed, state_name),
            device=target.weight.device,
        )
        parametrize.register_parametrization(target, "weight", recovery, unsafe=True)
        if not torch.equal(target.weight.detach(), target.parametrizations.weight.original.detach()):
            raise RuntimeError(f"step-zero structured identity failed: {state_name}")
        rows.append(RegisteredStructuredRecovery(state_name, recovery))
    if not rows:
        raise RuntimeError("artifact contains no structured-axis matrices")
    return rows


@torch.no_grad()
def materialize_structured_recovery(
    payload: dict[str, Any], rows: list[RegisteredStructuredRecovery]
) -> dict[str, int | float]:
    changed = weights = absolute_steps = 0
    for row in rows:
        entry = payload["state_dict"][row.state_name]
        module = row.module
        if module.mode == "exact":
            codes = module.exact_codes().cpu()
            base = module.base_codes.cpu()
            delta = (codes.to(torch.int16) - base.to(torch.int16)).abs()
            entry["packed"] = torch.from_numpy(
                pack_bits(codes.numpy().astype(np.uint32), int(entry["bits"]))
            )
        else:
            values = module.selected_weight(physical=True).to(module.base_values.dtype).cpu()
            dense = pack_tensor(values, 4, group_size=int(entry["group"]))
            base = module.base_codes.cpu()
            raw = unpack_bits(dense["packed"].numpy(), 4, base.numel())
            codes = torch.from_numpy(raw.astype(np.uint8)).reshape(base.shape)
            delta = (codes.to(torch.int16) - base.to(torch.int16)).abs()
            for key in (
                "packed", "scale", "bits", "group", "symmetric", "dtype",
                "scale_normalization", "scale_exponent", "zero",
            ):
                if key in dense:
                    entry[key] = dense[key]
                else:
                    entry.pop(key, None)
        changed += int(delta.ne(0).sum())
        weights += int(delta.numel())
        absolute_steps += int(delta.sum())
    return {
        "tensors": len(rows),
        "weights": weights,
        "changed_codes": changed,
        "changed_fraction": changed / max(weights, 1),
        "absolute_code_steps": absolute_steps,
    }
