"""Real bit-packing — turning our analytic sizes into actual bytes on disk.

Everything so far has used *simulated* quantization: weights rounded onto a
coarse grid but stored back as bf16, with the compressed size computed
analytically from the recipe. That is the right tool for research — it isolates
accuracy effects without committing to a format — but a submission is scored on
bytes that actually exist.

This module closes that gap. `pack_tensor` stores an n-bit quantized tensor as
a flat `uint8` buffer plus fp16 scales, so `numel * element_size` over the saved
state dict equals the number we have been reporting. `unpack_tensor` inverts it.

Sub-byte widths are packed densely (two 4-bit values per byte, eight 3-bit
values per three bytes, and so on) rather than padded to a byte, because padding
would silently inflate 3-bit to 4-bit and make our size claims wrong.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

# Packing 2.26B values at once would materialise a ~9 GB bit array, so the
# general path works in chunks.
CHUNK = 1 << 24


def _pack_uint8_chunked(values: np.ndarray, bits: int) -> np.ndarray:
    out = []
    for start in range(0, values.size, CHUNK):
        chunk = values[start : start + CHUNK]
        bit_planes = ((chunk[:, None] >> np.arange(bits - 1, -1, -1)) & 1).astype(np.uint8)
        out.append(np.packbits(bit_planes.reshape(-1)))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.uint8)


def _unpack_uint8_chunked(packed: np.ndarray, bits: int, count: int) -> np.ndarray:
    bit_stream = np.unpackbits(packed)[: count * bits].reshape(count, bits)
    weights = (1 << np.arange(bits - 1, -1, -1)).astype(np.uint32)
    return (bit_stream * weights).sum(axis=1).astype(np.uint32)


def pack_bits(values: np.ndarray, bits: int) -> np.ndarray:
    """Pack unsigned integers of width ``bits`` into a dense uint8 buffer."""
    flat = np.ascontiguousarray(values.reshape(-1)).astype(np.uint32)
    if bits == 8:
        return flat.astype(np.uint8)
    if bits == 4:
        # Fast path: two nibbles per byte. Pad to even length.
        padded = np.pad(flat, (0, flat.size % 2)).astype(np.uint8)
        return (padded[0::2] << 4 | padded[1::2]).astype(np.uint8)
    if bits == 16:
        return flat.astype(np.uint16).view(np.uint8)
    # Preserve widths above eight bits. The general bit-plane packer accepts
    # uint32 values; narrowing here silently wrapped 9--15 bit codes.
    return _pack_uint8_chunked(flat, bits)


def unpack_bits(packed: np.ndarray, bits: int, count: int) -> np.ndarray:
    if bits == 8:
        return packed[:count].astype(np.uint32)
    if bits == 4:
        high, low = packed >> 4, packed & 0x0F
        return np.stack([high, low], axis=1).reshape(-1)[:count].astype(np.uint32)
    if bits == 16:
        return packed.view(np.uint16)[:count].astype(np.uint32)
    return _unpack_uint8_chunked(packed, bits, count)


def _store_scale(
    scale: torch.Tensor,
    normalization: str,
) -> tuple[torch.Tensor, int]:
    """Encode a positive scale field in two bytes per group.

    ``pow2`` is a block-floating representation: one exact power-of-two
    exponent is shared by the tensor entry, while every group retains an FP16
    mantissa.  It costs the same tensor bytes as raw FP16 scales but prevents
    the tiny scales used by 9--12 bit weights from falling into FP16's
    subnormal range.
    """
    if normalization == "none":
        return scale.reshape(-1).to(torch.float16), 0
    if normalization != "pow2":
        raise ValueError(
            f"unsupported scale normalization {normalization!r}; expected none or pow2"
        )
    maximum = float(scale.detach().abs().max()) if scale.numel() else 0.0
    exponent = 0 if maximum <= 0.0 else -math.floor(math.log2(maximum))
    # A normalized maximum in [1, 2) is comfortably inside FP16's normal
    # range.  The exponent is metadata (one small integer per entry), while
    # the charged scale stream remains one FP16 value per group.
    normalized = scale * math.ldexp(1.0, exponent)
    return normalized.reshape(-1).to(torch.float16), int(exponent)


def pack_tensor(
    weight: torch.Tensor,
    bits: int,
    group_size: int = 128,
    symmetric: bool = True,
    scale_normalization: str = "none",
) -> dict[str, Any]:
    """Quantize and pack one tensor into buffers whose bytes are the real cost."""
    if bits >= 16:
        return {"kind": "raw", "data": weight.to(torch.bfloat16).cpu()}

    shape = tuple(weight.shape)
    group = group_size if group_size > 0 and shape[-1] % group_size == 0 else shape[-1]
    flat = weight.detach().float().cpu().reshape(-1, group)

    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        scale = (flat.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
        q = torch.round(flat / scale).clamp(-qmax - 1, qmax)
        codes = (q + (qmax + 1)).to(torch.int64)  # shift to unsigned for packing
        zero = None
    else:
        qmax = 2**bits - 1
        wmin, wmax = flat.amin(dim=1, keepdim=True), flat.amax(dim=1, keepdim=True)
        scale = ((wmax - wmin) / qmax).clamp(min=1e-8)
        zero = torch.round(-wmin / scale)
        codes = torch.clamp(torch.round(flat / scale) + zero, 0, qmax).to(torch.int64)

    packed = pack_bits(codes.numpy().astype(np.uint32), bits)
    stored_scale, scale_exponent = _store_scale(scale, scale_normalization)
    entry = {
        "kind": "quant",
        "packed": torch.from_numpy(packed),  # uint8 -> 1 byte each, honestly counted
        "scale": stored_scale,
        "shape": shape,
        "bits": bits,
        "group": group,
        "symmetric": symmetric,
        "dtype": str(weight.dtype),
        "scale_normalization": scale_normalization,
    }
    entry["scale_exponent"] = scale_exponent
    if zero is not None:
        entry["zero"] = zero.reshape(-1).to(torch.float16)
    return entry


def unpack_tensor(entry: dict[str, Any]) -> torch.Tensor:
    if entry["kind"] == "raw":
        return entry["data"]

    bits, group, shape = entry["bits"], entry["group"], tuple(entry["shape"])
    count = int(np.prod(shape))
    codes = unpack_bits(entry["packed"].numpy(), bits, count)
    codes = torch.from_numpy(codes.astype(np.int64)).reshape(-1, group)
    scale = entry["scale"].float().reshape(-1, 1)
    scale = scale * math.ldexp(1.0, -int(entry.get("scale_exponent", 0)))

    if entry["symmetric"]:
        qmax = 2 ** (bits - 1) - 1
        values = (codes - (qmax + 1)).float() * scale
    else:
        values = (codes.float() - entry["zero"].float().reshape(-1, 1)) * scale

    dtype = getattr(torch, entry["dtype"].replace("torch.", ""))
    return values.reshape(shape).to(dtype)


def pack_rows(
    weight: torch.Tensor,
    row_ids: torch.Tensor,
    bits: int,
    group_size: int = 128,
    symmetric: bool = True,
) -> dict[str, Any]:
    """Pack selected rows while retaining the full tensor shape in metadata.

    The original token ids are preserved.  This matters for the course evaluator,
    which restores the original tokenizer after decompression.  At restore time the
    omitted rows can be filled deterministically and the selected rows scattered
    back to their original ids.
    """
    if weight.ndim != 2:
        raise ValueError(f"row packing requires a matrix, got shape {tuple(weight.shape)}")
    ids = row_ids.detach().to(device="cpu", dtype=torch.int64).sort().values
    if ids.numel() == 0:
        raise ValueError("row_ids must not be empty")
    if int(ids[0]) < 0 or int(ids[-1]) >= weight.shape[0]:
        raise ValueError(
            f"row ids [{int(ids[0])}, {int(ids[-1])}] outside 0..{weight.shape[0] - 1}"
        )
    if torch.unique_consecutive(ids).numel() != ids.numel():
        raise ValueError("row_ids contains duplicates")

    selected = weight.detach().cpu().index_select(0, ids)
    entry = pack_tensor(selected, bits, group_size=group_size, symmetric=symmetric)
    entry["kind"] = "quant_rows" if entry["kind"] == "quant" else "raw_rows"
    entry["full_shape"] = tuple(weight.shape)
    entry["row_ids"] = ids.to(torch.int32)
    return entry


def unpack_rows(entry: dict[str, Any], fill: str = "zero") -> torch.Tensor:
    """Expand a row-packed matrix with a deterministic omitted-row fill."""
    if entry["kind"] not in {"quant_rows", "raw_rows"}:
        raise ValueError(f"not a row-packed entry: {entry.get('kind')!r}")
    dense_entry = {**entry, "kind": "quant" if entry["kind"] == "quant_rows" else "raw"}
    selected = unpack_tensor(dense_entry)
    full_shape = tuple(entry["full_shape"])
    if fill == "zero":
        restored = torch.zeros(full_shape, dtype=selected.dtype)
    elif fill == "mean":
        mean_row = selected.float().mean(dim=0).to(selected.dtype)
        restored = mean_row.expand(full_shape[0], -1).clone()
    else:
        raise ValueError(f"unsupported row fill {fill!r}; expected zero or mean")
    restored.index_copy_(0, entry["row_ids"].long(), selected)
    return restored


def state_dict_bytes(packed: dict[str, dict[str, Any]]) -> int:
    """Real bytes of a packed state dict — the number a submission is scored on."""
    total = 0
    for entry in packed.values():
        for value in entry.values():
            if isinstance(value, torch.Tensor):
                total += value.numel() * value.element_size()
    return total
