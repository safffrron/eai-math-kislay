"""Physical Bucket-A codecs for the final known-tree promotion round.

The format stores every text tensor required to reconstruct an ordinary BF16
Hugging Face checkpoint.  Large MLP/GDN matrices use either a scalar A control,
an exactly invertible learned butterfly before that scalar code, or a binary
base with fixed-rate sparse residuals.  Full attention remains at three bits;
the retained 30k embedding rows remain at eight bits with the established
token-string predictor.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .artifact import EXCLUDED, PROTECTED
from .pack import pack_bits, unpack_bits, unpack_rows, unpack_tensor

FORMAT = "eaimath-a-promotion-v1"
ZLIB_MAGIC = b"EAIMATH_A_PROMOTION_ZLIB_V1\n"
CEILING_BYTES = 840_000_000
EMBED_RE = re.compile(r"embed_tokens|lm_head")
MLP_RE = re.compile(r"\.mlp\.")
GDN_RE = re.compile(r"linear_attn")
ATTN_RE = re.compile(r"self_attn")
EXCLUDED_RE = re.compile(EXCLUDED.pattern if hasattr(EXCLUDED, "pattern") else EXCLUDED)
PROTECTED_RE = re.compile(PROTECTED.pattern if hasattr(PROTECTED, "pattern") else PROTECTED)


def _effective_block(width: int, requested: int) -> int:
    block = min(width, requested)
    while block > 1 and (width % block or block & (block - 1)):
        block //= 2
    if block < 2:
        raise ValueError(f"no power-of-two butterfly block divides width {width}")
    return block


def apply_butterfly(
    values: torch.Tensor,
    angles: torch.Tensor,
    *,
    block: int,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply independent orthogonal butterfly blocks along the last axis."""
    width = values.shape[-1]
    if width % block:
        raise ValueError(f"width {width} is not divisible by butterfly block {block}")
    stages = int(math.log2(block))
    if tuple(angles.shape) != (stages, width // 2):
        raise ValueError(
            f"angle shape {tuple(angles.shape)} != {(stages, width // 2)}"
        )
    # The rotations below update paired views in place.  Clone first so a
    # float32 caller is never mutated and repeated optimizer steps build
    # independent autograd graphs.
    output = values.float().reshape(-1, width // block, block).clone()
    stage_order = range(stages - 1, -1, -1) if inverse else range(stages)
    for stage in stage_order:
        stride = 1 << stage
        groups = block // (2 * stride)
        paired = output.reshape(-1, width // block, groups, 2, stride)
        left = paired[..., 0, :].clone()
        right = paired[..., 1, :].clone()
        theta = angles[stage].reshape(width // block, groups, stride)
        if inverse:
            theta = -theta
        cosine = theta.cos().unsqueeze(0)
        sine = theta.sin().unsqueeze(0)
        paired[..., 0, :] = cosine * left + sine * right
        paired[..., 1, :] = -sine * left + cosine * right
        output = paired.reshape(-1, width // block, block)
    return output.reshape_as(values)


def _ternary_quantize(values: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    flat = values.float().reshape(-1, group)
    magnitude = flat.abs()
    mean = magnitude.mean(1, keepdim=True).clamp_min(1e-8)
    best = torch.zeros_like(flat)
    best_scale = mean
    best_error = torch.full((flat.shape[0], 1), float("inf"), device=flat.device)
    for multiplier in (0.30, 0.40, 0.50, 0.60, 0.75, 0.90):
        mask = magnitude >= mean * multiplier
        scale = (magnitude * mask).sum(1, keepdim=True) / mask.sum(
            1, keepdim=True
        ).clamp_min(1)
        candidate = flat.sign() * mask * scale
        error = (flat - candidate).square().mean(1, keepdim=True)
        replace = error < best_error
        best = torch.where(replace, candidate, best)
        best_scale = torch.where(replace, scale, best_scale)
        best_error = torch.where(replace, error, best_error)
    return best.reshape_as(values), best_scale.reshape(-1)


def _binary_quantize(values: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    flat = values.float().reshape(-1, group)
    scale = flat.abs().mean(1, keepdim=True).clamp_min(1e-8)
    candidate = torch.where(flat >= 0, scale, -scale)
    return candidate.reshape_as(values), scale.reshape(-1)


def fake_scalar_quantize(values: torch.Tensor, kind: str, group: int) -> torch.Tensor:
    if kind == "binary":
        return _binary_quantize(values, group)[0]
    if kind == "ternary":
        return _ternary_quantize(values, group)[0]
    raise ValueError(f"unsupported scalar kind: {kind}")


def train_butterfly_angles(
    weight: torch.Tensor,
    *,
    kind: str,
    importance: torch.Tensor | None,
    block: int = 256,
    steps: int = 24,
    max_rows: int = 128,
    seed: int = 2601,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Fit a bounded orthogonal transform on sampled rows with held-out rows."""
    if weight.ndim != 2:
        raise ValueError("butterfly training requires a matrix")
    width = weight.shape[1]
    block = _effective_block(width, block)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.randperm(weight.shape[0], generator=generator)
    take = min(weight.shape[0], max_rows * 2)
    order = order[:take].to(weight.device)
    train_ids = order[: min(max_rows, take)]
    hold_ids = order[min(max_rows, take) :]
    if not hold_ids.numel():
        hold_ids = train_ids
    train_weight = weight.float().index_select(0, train_ids)
    hold_weight = weight.float().index_select(0, hold_ids)
    coordinate = torch.ones(width, device=weight.device)
    if importance is not None and importance.numel() == width:
        coordinate = importance.to(weight.device).float().clamp_min(0)
        coordinate = coordinate / coordinate.mean().clamp_min(1e-12)
    stages = int(math.log2(block))
    angles = torch.nn.Parameter(torch.zeros(stages, width // 2, device=weight.device))
    optimizer = torch.optim.Adam([angles], lr=0.08)

    def reconstruction(source: torch.Tensor) -> torch.Tensor:
        transformed = apply_butterfly(source, angles, block=block)
        hard = fake_scalar_quantize(transformed, kind, block)
        straight_through = transformed + (hard - transformed).detach()
        return apply_butterfly(straight_through, angles, block=block, inverse=True)

    with torch.no_grad():
        initial = reconstruction(hold_weight)
        initial_loss = float(
            ((initial - hold_weight).square() * coordinate).mean()
        )
    best_loss = initial_loss
    best_angles = angles.detach().clone()
    # Artifact construction deliberately runs most tensor work under no_grad.
    # Re-enable autograd locally so this optimizer remains correct when called
    # from that memory-saving context.
    with torch.enable_grad():
        for _step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            candidate = reconstruction(train_weight)
            loss = ((candidate - train_weight).square() * coordinate).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([angles], 1.0)
            optimizer.step()
            with torch.no_grad():
                held = reconstruction(hold_weight)
                held_loss = float(
                    ((held - hold_weight).square() * coordinate).mean()
                )
                if held_loss < best_loss:
                    best_loss = held_loss
                    best_angles = angles.detach().clone()
    improvement = (initial_loss - best_loss) / max(initial_loss, 1e-12)
    return best_angles.to(device="cpu", dtype=torch.float16), {
        "block": block,
        "steps": steps,
        "train_rows": int(train_ids.numel()),
        "holdout_rows": int(hold_ids.numel()),
        "initial_weighted_mse": initial_loss,
        "best_weighted_mse": best_loss,
        "heldout_improvement": improvement,
    }


def _pack_trits(codes: np.ndarray) -> torch.Tensor:
    flat = np.asarray(codes, dtype=np.uint8).reshape(-1)
    padding = (-flat.size) % 5
    if padding:
        flat = np.pad(flat, (0, padding), constant_values=1)
    groups = flat.reshape(-1, 5).astype(np.uint16)
    packed = (
        groups[:, 0]
        + 3 * groups[:, 1]
        + 9 * groups[:, 2]
        + 27 * groups[:, 3]
        + 81 * groups[:, 4]
    ).astype(np.uint8)
    return torch.from_numpy(packed)


def _unpack_trits(packed: torch.Tensor, count: int) -> torch.Tensor:
    values = packed.numpy().astype(np.uint16)
    powers = np.asarray([1, 3, 9, 27, 81], dtype=np.uint16)
    codes = ((values[:, None] // powers[None, :]) % 3).reshape(-1)[:count]
    return torch.from_numpy(codes.astype(np.int8))


def pack_scalar_entry(
    weight: torch.Tensor,
    *,
    kind: str,
    group: int = 256,
    angles: torch.Tensor | None = None,
    block: int = 256,
) -> tuple[dict[str, Any], torch.Tensor]:
    source = weight.detach().float()
    if angles is not None:
        source = apply_butterfly(
            source,
            angles.to(source.device).float(),
            block=block,
        )
    quantized, scale = (
        _binary_quantize(source, group)
        if kind == "binary"
        else _ternary_quantize(source, group)
    )
    if kind == "binary":
        codes = (quantized.reshape(-1, group) >= 0).to(torch.uint8)
        packed = torch.from_numpy(
            pack_bits(codes.cpu().numpy().astype(np.uint32), 1)
        )
    elif kind == "ternary":
        normalized = quantized.reshape(-1, group) / scale[:, None]
        codes = normalized.sign().to(torch.int8).add(1)
        packed = _pack_trits(codes.cpu().numpy())
    else:
        raise ValueError(kind)
    entry: dict[str, Any] = {
        "kind": "scalar",
        "scalar_kind": kind,
        "packed": packed,
        "scale": scale.cpu().to(torch.float16),
        "shape": tuple(weight.shape),
        "group": group,
        "dtype": str(weight.dtype),
    }
    if angles is not None:
        entry["angles"] = angles.cpu().to(torch.float16)
        entry["butterfly_block"] = block
    restored = unpack_promotion_entry(entry)
    return entry, restored


def pack_sparse_entry(
    weight: torch.Tensor,
    *,
    group: int = 256,
    outliers: int = 8,
    importance: torch.Tensor | None = None,
    angles: torch.Tensor | None = None,
    block: int = 256,
) -> tuple[dict[str, Any], torch.Tensor]:
    source = weight.detach().float()
    if angles is not None:
        source = apply_butterfly(
            source,
            angles.to(source.device).float(),
            block=block,
        )
    flat = source.reshape(-1, group)
    first_scale = flat.abs().mean(1, keepdim=True).clamp_min(1e-8)
    first = torch.where(flat >= 0, first_scale, -first_scale)
    score = (flat - first).square()
    if importance is not None and importance.numel() == weight.shape[-1]:
        coordinate = importance.to(source.device).float().clamp_min(0)
        coordinate = coordinate / coordinate.mean().clamp_min(1e-12)
        score = score * coordinate.reshape(1, -1).expand(weight.shape[0], -1).reshape_as(flat)
    positions = score.topk(outliers, dim=1).indices
    mask = torch.zeros_like(flat, dtype=torch.bool)
    mask.scatter_(1, positions, True)
    base_scale = (
        (flat.abs() * ~mask).sum(1, keepdim=True)
        / (~mask).sum(1, keepdim=True).clamp_min(1)
    ).clamp_min(1e-8)
    base = torch.where(flat >= 0, base_scale, -base_scale)
    residual = (flat - base).gather(1, positions)
    residual_scale = (residual.abs().amax(1, keepdim=True) / 127).clamp_min(1e-8)
    residual_codes = (residual / residual_scale).round().clamp(-128, 127).to(torch.int8)
    signs = (flat >= 0).to(torch.uint8)
    packed_signs = torch.from_numpy(
        pack_bits(signs.cpu().numpy().astype(np.uint32), 1)
    )
    position_dtype = torch.uint8 if group <= 256 else torch.int16
    entry: dict[str, Any] = {
        "kind": "sparse_binary",
        "signs": packed_signs,
        "base_scale": base_scale.reshape(-1).cpu().to(torch.float16),
        "positions": positions.cpu().to(position_dtype),
        "residual_codes": residual_codes.cpu(),
        "residual_scale": residual_scale.reshape(-1).cpu().to(torch.float16),
        "shape": tuple(weight.shape),
        "group": group,
        "outliers": outliers,
        "dtype": str(weight.dtype),
    }
    if angles is not None:
        entry["angles"] = angles.cpu().to(torch.float16)
        entry["butterfly_block"] = block
    restored = unpack_promotion_entry(entry)
    return entry, restored


def unpack_promotion_entry(entry: Mapping[str, Any]) -> torch.Tensor:
    kind = entry["kind"]
    if kind == "raw":
        return entry["data"]
    if kind in {"quant", "quant_rows", "raw_rows"}:
        return unpack_tensor(dict(entry)) if kind == "quant" else unpack_rows(dict(entry))
    shape = tuple(entry["shape"])
    group = int(entry["group"])
    count = int(np.prod(shape))
    dtype = getattr(torch, str(entry["dtype"]).replace("torch.", ""))
    if kind == "scalar":
        if entry["scalar_kind"] == "binary":
            raw = unpack_bits(entry["packed"].numpy(), 1, count)
            codes = torch.from_numpy(raw.astype(np.int8)).reshape(-1, group)
            signs = codes.float().mul(2).sub(1)
        else:
            codes = _unpack_trits(entry["packed"], count).reshape(-1, group)
            signs = codes.float().sub(1)
        values = signs * entry["scale"].float().reshape(-1, 1)
    elif kind == "sparse_binary":
        raw = unpack_bits(entry["signs"].numpy(), 1, count)
        signs = torch.from_numpy(raw.astype(np.int8)).reshape(-1, group).float().mul(2).sub(1)
        values = signs * entry["base_scale"].float().reshape(-1, 1)
        positions = entry["positions"].long()
        residual = entry["residual_codes"].float() * entry[
            "residual_scale"
        ].float().reshape(-1, 1)
        values.scatter_add_(1, positions, residual)
    else:
        raise ValueError(f"unknown promotion entry kind: {kind}")
    values = values.reshape(shape)
    if "angles" in entry:
        values = apply_butterfly(
            values,
            entry["angles"].float(),
            block=int(entry["butterfly_block"]),
            inverse=True,
        )
    return values.to(dtype)


def tensor_bytes(value: Any, seen: set[int] | None = None) -> int:
    seen = set() if seen is None else seen
    if isinstance(value, torch.Tensor):
        pointer = value.data_ptr()
        if pointer and pointer in seen:
            return 0
        if pointer:
            seen.add(pointer)
        return value.numel() * value.element_size()
    if isinstance(value, Mapping):
        return sum(tensor_bytes(item, seen) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(item, seen) for item in value)
    return 0


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def save_promotion_artifact(payload: Mapping[str, Any], path: Path) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".raw", delete=False) as handle:
        raw = Path(handle.name)
    try:
        torch.save(dict(payload), raw)
        raw_bytes = raw.stat().st_size
        if raw_bytes < CEILING_BYTES - 1_000_000:
            raw.replace(path)
            codec = "none"
        else:
            compressor = zlib.compressobj(level=3)
            with raw.open("rb") as source, path.open("wb") as target:
                target.write(ZLIB_MAGIC)
                while block := source.read(8 * 1024 * 1024):
                    target.write(compressor.compress(block))
                target.write(compressor.flush())
            codec = "zlib"
    finally:
        raw.unlink(missing_ok=True)
    # Derive representation bytes from the exact objects being serialized.
    # Callers may report useful component-level estimates, but they cannot
    # override this artifact-wide accounting invariant.
    represented_bytes = tensor_bytes(
        {
            "state_dict": payload["state_dict"],
            "keep_ids": payload["keep_ids"],
            "embedding_predictor": payload["embedding_predictor"],
        }
    )
    report = {
        **dict(payload.get("report", {})),
        "tensor_bytes": represented_bytes,
        "raw_disk_bytes": raw_bytes,
        "disk_bytes": path.stat().st_size,
        "lossless_codec": codec,
        "sha256": _sha256(path),
        "save_seconds": round(time.time() - started, 2),
    }
    sidecar = path.with_suffix(path.suffix + ".json")
    sidecar.write_text(json.dumps(report, indent=2) + "\n")
    report["charged_bytes"] = path.stat().st_size + sidecar.stat().st_size
    report["margin_bytes"] = CEILING_BYTES - report["charged_bytes"]
    sidecar.write_text(json.dumps(report, indent=2) + "\n")
    report["charged_bytes"] = path.stat().st_size + sidecar.stat().st_size
    report["margin_bytes"] = CEILING_BYTES - report["charged_bytes"]
    sidecar.write_text(json.dumps(report, indent=2) + "\n")
    if report["charged_bytes"] >= CEILING_BYTES:
        raise RuntimeError(
            f"promotion artifact is outside Bucket A: {report['charged_bytes']:,}"
        )
    return report


def load_promotion_artifact(path: Path) -> dict[str, Any]:
    with path.open("rb") as source:
        magic = source.read(len(ZLIB_MAGIC))
        if magic == ZLIB_MAGIC:
            decompressor = zlib.decompressobj()
            with tempfile.TemporaryFile(dir=path.parent) as restored:
                while block := source.read(8 * 1024 * 1024):
                    restored.write(decompressor.decompress(block))
                restored.write(decompressor.flush())
                if not decompressor.eof:
                    raise ValueError(f"truncated promotion artifact: {path}")
                restored.seek(0)
                payload = torch.load(restored, map_location="cpu", weights_only=False)
        else:
            source.seek(0)
            payload = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError(f"unsupported promotion artifact: {path}")
    return payload
