"""Physical codecs for the post-exhaustion Round-29 frontier campaign.

The representations in this module are intentionally self-contained.  Every
tensor needed by a decoder is charged by :func:`eaimath.pack.state_dict_bytes`;
training-time saliency, masks and SVD workspaces never enter the artifact.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .pack import pack_bits, pack_tensor, unpack_bits, unpack_tensor


PAIR_TABLE = torch.tensor(
    ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)), dtype=torch.int64
)


def pack_astc_6x6(weight: torch.Tensor) -> tuple[dict[str, Any], dict[str, float | int]]:
    """Encode 36 weights in exactly 128 payload bits.

    Each block stores two signed 10-bit endpoints and thirty-six 3-bit
    interpolation indices.  A single FP16 tensor scale maps endpoint integers
    back to the source range.  This is the exact project codec corresponding
    to the 3.56-bpw ASTC premise; it does not claim bitstream compatibility
    with a hardware texture unit.
    """
    source = weight.detach().float().cpu().flatten()
    padded_count = (-source.numel()) % 36
    padded = torch.nn.functional.pad(source, (0, padded_count)).reshape(-1, 36)
    maximum = float(padded.abs().max()) if padded.numel() else 0.0
    endpoint_scale = max(maximum / 511.0, 1e-8)
    low = padded.amin(1)
    high = padded.amax(1)
    endpoint_codes = torch.stack((low, high), 1).div(endpoint_scale).round().clamp(-512, 511)
    endpoint_codes = endpoint_codes.add(512).to(torch.int64)
    decoded_endpoints = (endpoint_codes.float() - 512) * endpoint_scale
    decoded_low, decoded_high = decoded_endpoints[:, :1], decoded_endpoints[:, 1:]
    step = (decoded_high - decoded_low).clamp_min(1e-8) / 7
    indices = ((padded - decoded_low) / step).round().clamp(0, 7).to(torch.int64)
    restored = (decoded_low + indices.float() * step).flatten()[: source.numel()]
    delta = restored - source
    endpoint_np = endpoint_codes.numpy().astype(np.uint16)
    index_np = indices.numpy().astype(np.uint8)
    endpoint_bits = ((endpoint_np[:, :, None] >> np.arange(9, -1, -1)) & 1).astype(np.uint8)
    index_bits = ((index_np[:, :, None] >> np.arange(2, -1, -1)) & 1).astype(np.uint8)
    block_bits = np.concatenate(
        (endpoint_bits.reshape(padded.shape[0], 20), index_bits.reshape(padded.shape[0], 108)),
        axis=1,
    )
    packed_blocks = np.packbits(block_bits.reshape(-1))
    entry: dict[str, Any] = {
        "kind": "astc_6x6",
        "packed": torch.from_numpy(packed_blocks),
        "endpoint_scale": torch.tensor([endpoint_scale], dtype=torch.float16),
        "shape": tuple(weight.shape),
        "source_count": source.numel(),
        "blocks": padded.shape[0],
        "dtype": str(weight.dtype),
    }
    report = {
        "blocks": int(padded.shape[0]),
        "payload_bytes": int(entry["packed"].numel()),
        "rmse": float(delta.square().mean().sqrt()),
        "max_abs_error": float(delta.abs().max()),
    }
    return entry, report


def unpack_astc_6x6(entry: dict[str, Any]) -> torch.Tensor:
    blocks = int(entry["blocks"])
    bits = np.unpackbits(entry["packed"].numpy())[: blocks * 128].reshape(blocks, 128)
    endpoint_bits = bits[:, :20].reshape(blocks, 2, 10)
    endpoint_weights = (1 << np.arange(9, -1, -1)).astype(np.uint16)
    endpoints = torch.from_numpy((endpoint_bits * endpoint_weights).sum(2).astype(np.int16))
    endpoints = (endpoints.float() - 512) * entry["endpoint_scale"].float()[0]
    index_bits = bits[:, 20:].reshape(blocks, 36, 3)
    index_weights = (1 << np.arange(2, -1, -1)).astype(np.uint8)
    indices = torch.from_numpy((index_bits * index_weights).sum(2).astype(np.int16)).float()
    low, high = endpoints[:, :1], endpoints[:, 1:]
    values = low + indices * ((high - low).clamp_min(1e-8) / 7)
    dtype = getattr(torch, entry["dtype"].replace("torch.", ""))
    return values.flatten()[: int(entry["source_count"])].reshape(entry["shape"]).to(dtype)


def _pair_codes(mask: torch.Tensor) -> torch.Tensor:
    # mask: [..., 4], exactly two true entries.
    table = PAIR_TABLE.to(mask.device)
    matches = mask[..., None, :].eq(
        torch.nn.functional.one_hot(table, num_classes=4).sum(1).bool()
    ).all(-1)
    return matches.float().argmax(-1).long()


def _quantize_sparse_base(
    weight: torch.Tensor, importance: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, columns = weight.shape
    if columns % 128 or columns % 4:
        raise ValueError(f"2:4 codec requires input width divisible by 128; got {columns}")
    values = weight.float().reshape(rows, columns // 4, 4)
    if importance is None or importance.numel() != columns:
        score = values.abs()
    else:
        score = values.abs() * importance.float().clamp_min(1e-12).sqrt().reshape(1, -1, 4)
    keep = score.topk(2, dim=-1).indices
    mask = torch.zeros_like(values, dtype=torch.bool).scatter_(-1, keep, True)
    selector = _pair_codes(mask)
    groups = values.reshape(rows, columns // 128, 128)
    group_mask = mask.reshape_as(groups)
    scale = groups.masked_fill(~group_mask, 0).abs().amax(-1).clamp_min(1e-8) / 7
    expanded_scale = scale[:, :, None].expand(-1, -1, 128).reshape_as(values)
    quantized = (values / expanded_scale).round().clamp(-8, 7).to(torch.int64)
    retained = quantized.masked_select(mask).reshape(rows, columns // 4, 2)
    base = torch.zeros_like(values).masked_scatter(mask, retained.float())
    base = (base * expanded_scale).reshape_as(weight)
    return base, selector, retained.add(8), scale


def _low_rank_residual(
    residual: torch.Tensor,
    rank: int,
    importance: torch.Tensor | None,
    *,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if rank <= 0:
        return (
            torch.empty((residual.shape[0], 0), device=residual.device),
            torch.empty((0, residual.shape[1]), device=residual.device),
        )
    if importance is None or importance.numel() != residual.shape[1]:
        root = torch.ones(residual.shape[1], device=residual.device)
    else:
        normalized = importance.float().clamp_min(1e-12)
        normalized = normalized / normalized.mean().clamp_min(1e-12)
        root = normalized.sqrt().clamp(1e-3, 1e3)
    weighted = residual.float() * root[None, :]
    q = min(rank + 8, min(weighted.shape))
    devices = [residual.device.index or 0] if residual.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        u, s, v = torch.svd_lowrank(weighted, q=q, niter=2)
    left = u[:, :rank] * s[:rank]
    right = v[:, :rank].T / root[None, :]
    return left, right


def pack_slim_2of4(
    weight: torch.Tensor,
    *,
    importance: torch.Tensor | None,
    rank: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, float | int]]:
    base, selectors, retained, scales = _quantize_sparse_base(weight, importance)
    left, right = _low_rank_residual(weight.float() - base, rank, importance, seed=seed)
    restored = base + left @ right
    delta = restored - weight.float()
    entry: dict[str, Any] = {
        "kind": "slim_2of4",
        "selectors": torch.from_numpy(
            pack_bits(selectors.detach().cpu().numpy().astype(np.uint32), 3)
        ),
        "values": torch.from_numpy(
            pack_bits(retained.detach().cpu().numpy().astype(np.uint32), 4)
        ),
        "scale": scales.detach().cpu().to(torch.float16),
        "left": left.detach().cpu().to(torch.float16),
        "right": right.detach().cpu().to(torch.float16),
        "shape": tuple(weight.shape),
        "rank": rank,
        "dtype": str(weight.dtype),
    }
    return entry, {
        "rank": rank,
        "rmse": float(delta.square().mean().sqrt()),
        "max_abs_error": float(delta.abs().max()),
    }


def unpack_slim_2of4(entry: dict[str, Any]) -> torch.Tensor:
    rows, columns = tuple(entry["shape"])
    quartets = rows * columns // 4
    selector = unpack_bits(entry["selectors"].numpy(), 3, quartets)
    selector = torch.from_numpy(selector.astype(np.int64)).reshape(rows, columns // 4)
    retained = unpack_bits(entry["values"].numpy(), 4, rows * columns // 2)
    retained = torch.from_numpy(retained.astype(np.int16)).reshape(rows, columns // 4, 2)
    retained = retained.float() - 8
    pairs = PAIR_TABLE.index_select(0, selector.flatten()).reshape(rows, columns // 4, 2)
    sparse = torch.zeros((rows, columns // 4, 4), dtype=torch.float32)
    sparse.scatter_(-1, pairs, retained)
    scale = entry["scale"].float()[:, :, None].expand(-1, -1, 128)
    sparse = sparse.reshape(rows, columns // 128, 128) * scale
    value = sparse.reshape(rows, columns)
    if int(entry["rank"]):
        value = value + entry["left"].float() @ entry["right"].float()
    dtype = getattr(torch, entry["dtype"].replace("torch.", ""))
    return value.to(dtype)


def pack_patch_tiles(
    weight: torch.Tensor,
    *,
    importance: torch.Tensor | None,
    rank: int,
    dense_fraction: float,
    seed: int,
    tile_rows: int = 64,
    tile_columns: int = 128,
) -> tuple[dict[str, Any], dict[str, float | int]]:
    """Adaptive dense-W4 / 2:4-W4 tiles plus a charged low-rank residual."""
    rows, columns = weight.shape
    if rows % tile_rows or columns % tile_columns:
        raise ValueError(f"PATCH tiles do not divide {tuple(weight.shape)}")
    tiles = (
        weight.float()
        .reshape(rows // tile_rows, tile_rows, columns // tile_columns, tile_columns)
        .permute(0, 2, 1, 3)
        .reshape(-1, tile_rows, tile_columns)
    )
    if importance is None or importance.numel() != columns:
        tile_importance = torch.ones((columns // tile_columns, tile_columns), device=weight.device)
    else:
        tile_importance = importance.float().clamp_min(1e-12).reshape(columns // tile_columns, tile_columns)
    tile_importance = tile_importance.repeat(rows // tile_rows, 1)
    dense_scale = tiles.abs().amax((1, 2)).clamp_min(1e-8) / 7
    dense_codes = (tiles / dense_scale[:, None, None]).round().clamp(-8, 7)
    dense = dense_codes * dense_scale[:, None, None]

    sparse_rows = tiles.reshape(-1, tile_columns)
    expanded_importance = tile_importance[:, None, :].expand(-1, tile_rows, -1).reshape_as(sparse_rows)
    sparse, selectors, retained, sparse_scale = _quantize_sparse_base(
        sparse_rows, expanded_importance.mean(0)
    )
    sparse = sparse.reshape_as(tiles)
    sparse_codes = retained.reshape(tiles.shape[0], tile_rows, tile_columns // 4, 2)
    sparse_selectors = selectors.reshape(tiles.shape[0], tile_rows, tile_columns // 4)
    sparse_scale = sparse_scale.reshape(tiles.shape[0], tile_rows, 1)

    weighted = tile_importance[:, None, :]
    dense_error = ((tiles - dense).square() * weighted).sum((1, 2))
    sparse_error = ((tiles - sparse).square() * weighted).sum((1, 2))
    gains = sparse_error - dense_error
    dense_count = max(1, min(tiles.shape[0] - 1, round(tiles.shape[0] * dense_fraction)))
    dense_ids = gains.topk(dense_count).indices
    is_dense = torch.zeros(tiles.shape[0], dtype=torch.bool, device=weight.device)
    is_dense[dense_ids] = True
    base_tiles = torch.where(is_dense[:, None, None], dense, sparse)
    base = (
        base_tiles.reshape(rows // tile_rows, columns // tile_columns, tile_rows, tile_columns)
        .permute(0, 2, 1, 3)
        .reshape(rows, columns)
    )
    left, right = _low_rank_residual(weight.float() - base, rank, importance, seed=seed)
    restored = base + left @ right
    delta = restored - weight.float()
    entry: dict[str, Any] = {
        "kind": "patch_tiles",
        "tile_map": torch.from_numpy(
            pack_bits(is_dense.detach().cpu().numpy().astype(np.uint32), 1)
        ),
        "dense_codes": torch.from_numpy(pack_bits(
            dense_codes[is_dense].detach().cpu().add(8).to(torch.int64).numpy().astype(np.uint32), 4
        )),
        "dense_scale": dense_scale[is_dense].detach().cpu().to(torch.float16),
        "sparse_selectors": torch.from_numpy(pack_bits(
            sparse_selectors[~is_dense].detach().cpu().numpy().astype(np.uint32), 3
        )),
        "sparse_values": torch.from_numpy(pack_bits(
            sparse_codes[~is_dense].detach().cpu().numpy().astype(np.uint32), 4
        )),
        "sparse_scale": sparse_scale[~is_dense].detach().cpu().to(torch.float16),
        "left": left.detach().cpu().to(torch.float16),
        "right": right.detach().cpu().to(torch.float16),
        "shape": tuple(weight.shape),
        "tile_rows": tile_rows,
        "tile_columns": tile_columns,
        "tile_count": tiles.shape[0],
        "dense_count": dense_count,
        "rank": rank,
        "dtype": str(weight.dtype),
    }
    return entry, {
        "rank": rank,
        "tiles": int(tiles.shape[0]),
        "dense_tiles": dense_count,
        "dense_fraction": dense_count / tiles.shape[0],
        "rmse": float(delta.square().mean().sqrt()),
        "max_abs_error": float(delta.abs().max()),
    }


def unpack_patch_tiles(entry: dict[str, Any]) -> torch.Tensor:
    rows, columns = tuple(entry["shape"])
    tr, tc = int(entry["tile_rows"]), int(entry["tile_columns"])
    count, dense_count = int(entry["tile_count"]), int(entry["dense_count"])
    tile_map = torch.from_numpy(unpack_bits(entry["tile_map"].numpy(), 1, count).astype(bool))
    tiles = torch.zeros((count, tr, tc), dtype=torch.float32)
    dense_codes = unpack_bits(entry["dense_codes"].numpy(), 4, dense_count * tr * tc)
    dense_codes = torch.from_numpy(dense_codes.astype(np.int16)).reshape(dense_count, tr, tc)
    tiles[tile_map] = (dense_codes.float() - 8) * entry["dense_scale"].float()[:, None, None]
    sparse_count = count - dense_count
    selectors = unpack_bits(entry["sparse_selectors"].numpy(), 3, sparse_count * tr * tc // 4)
    selectors = torch.from_numpy(selectors.astype(np.int64)).reshape(sparse_count, tr, tc // 4)
    values = unpack_bits(entry["sparse_values"].numpy(), 4, sparse_count * tr * tc // 2)
    values = torch.from_numpy(values.astype(np.int16)).reshape(sparse_count, tr, tc // 4, 2)
    pairs = PAIR_TABLE.index_select(0, selectors.flatten()).reshape(sparse_count, tr, tc // 4, 2)
    sparse = torch.zeros((sparse_count, tr, tc // 4, 4), dtype=torch.float32)
    sparse.scatter_(-1, pairs, values.float() - 8)
    sparse = sparse.reshape(sparse_count, tr, tc)
    sparse = sparse * entry["sparse_scale"].float()
    tiles[~tile_map] = sparse
    base = (
        tiles.reshape(rows // tr, columns // tc, tr, tc)
        .permute(0, 2, 1, 3)
        .reshape(rows, columns)
    )
    if int(entry["rank"]):
        base = base + entry["left"].float() @ entry["right"].float()
    dtype = getattr(torch, entry["dtype"].replace("torch.", ""))
    return base.to(dtype)


def pack_structured_axis(
    weight: torch.Tensor, indices: torch.Tensor, *, axis: int
) -> dict[str, Any]:
    indices = indices.detach().cpu().long().sort().values
    selected = weight.detach().cpu().index_select(axis, indices)
    dense = pack_tensor(selected, 4, group_size=128)
    return {
        **dense,
        "kind": "structured_axis",
        "selected_shape": dense["shape"],
        "full_shape": tuple(weight.shape),
        "axis": axis,
        "indices": indices.to(torch.int16),
    }


def unpack_structured_axis(entry: dict[str, Any]) -> torch.Tensor:
    dense = {**entry, "kind": "quant", "shape": tuple(entry["selected_shape"])}
    selected = unpack_tensor(dense)
    value = torch.zeros(tuple(entry["full_shape"]), dtype=selected.dtype)
    value.index_copy_(int(entry["axis"]), entry["indices"].long(), selected)
    return value
