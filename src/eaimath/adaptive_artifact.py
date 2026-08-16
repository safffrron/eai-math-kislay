"""Physical packing for the Round-14 block-adaptive Bucket-C representation.

The research builder selects one bit width per output-row block, but evaluates
the resulting values as an ordinary BF16 Hugging Face checkpoint.  This module
turns that selection into the actual submission object: densely packed integer
codes, FP16 group scales, one uint8 width selector per adaptive block, and BF16
passthrough tensors for protected parameters.

Unlike the older nested Bucket-B artifact, ``state_dict`` here is deliberately a
flat mapping of names to tensors.  The course starter's size audit counts only
immediate tensor values, so this layout makes its tensor-payload report equal to
the exact representation accounting instead of accidentally reporting zero.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Mapping

import torch

from .model import load_model, save_checkpoint
from .pack import pack_tensor, unpack_tensor
from .quantize import EXCLUDED, QuantSpec, quantize_dequantize

FORMAT = "eaimath-block-adaptive-c-v1"
EXCLUDED_RE = re.compile(EXCLUDED)
PROTECTED_RE = re.compile(r"A_log|dt_bias|conv1d|in_proj_a|in_proj_b|norm|bias")
ADAPTIVE_RE = re.compile(r"linear_attn|self_attn|\.mlp\.")


def tensor_payload_bytes(tensors: Mapping[str, torch.Tensor]) -> int:
    """Bytes counted by the starter evaluator's immediate state-dict audit."""
    return sum(int(value.numel()) * int(value.element_size()) for value in tensors.values())


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _is_adaptive(name: str, tensor: torch.Tensor) -> bool:
    return (
        tensor.ndim == 2
        and name.endswith(".weight")
        and not PROTECTED_RE.search(name)
        and bool(ADAPTIVE_RE.search(name))
    )


def _store_entry(
    entry: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    prefix: str,
) -> dict[str, Any]:
    """Move entry tensors into the flat payload and retain JSON-safe metadata."""
    metadata: dict[str, Any] = {}
    tensor_keys: dict[str, str] = {}
    for field, value in entry.items():
        if isinstance(value, torch.Tensor):
            key = f"{prefix}.{field}"
            if key in tensors:
                raise KeyError(f"duplicate artifact tensor key: {key}")
            tensors[key] = value.detach().cpu().contiguous()
            tensor_keys[field] = key
        elif isinstance(value, tuple):
            metadata[field] = list(value)
        else:
            metadata[field] = value
    metadata["tensor_keys"] = tensor_keys
    return metadata


def _load_entry(metadata: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    entry = {key: value for key, value in metadata.items() if key != "tensor_keys"}
    for field, key in metadata.get("tensor_keys", {}).items():
        if key not in tensors:
            raise KeyError(f"artifact tensor is missing: {key}")
        entry[field] = tensors[key]
    if "shape" in entry:
        entry["shape"] = tuple(entry["shape"])
    return entry


def _row_ids(widths: torch.Tensor, bit_width: int, rows: int, block: int) -> torch.Tensor:
    selected: list[int] = []
    for block_index, width in enumerate(widths.tolist()):
        if int(width) != bit_width:
            continue
        start = block_index * block
        selected.extend(range(start, min(rows, start + block)))
    return torch.tensor(selected, dtype=torch.int64)


def pack_block_adaptive_state(
    state_dict: Mapping[str, torch.Tensor],
    allocation_report: Mapping[str, Any],
    *,
    reference_state_dict: Mapping[str, torch.Tensor] | None = None,
    scale_normalization: str = "none",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pack a block-adaptive BF16 state dict and verify exact byte accounting.

    ``state_dict`` should be the unquantized learned source.  When supplied,
    ``reference_state_dict`` is the expanded fake-quant checkpoint used during
    research evaluation; the reported repack error then proves that physical
    codes reproduce that evaluated model without applying a second quantizer.
    """
    if allocation_report.get("format") != FORMAT:
        raise ValueError(
            f"expected allocation format {FORMAT!r}, got {allocation_report.get('format')!r}"
        )
    selected_bits = allocation_report.get("selected_bits")
    if not isinstance(selected_bits, dict) or not selected_bits:
        raise ValueError("allocation report has no selected_bits mapping")
    block = int(allocation_report.get("row_block", 0))
    group_size = int(allocation_report.get("group_size", 0))
    if block <= 0 or group_size <= 0:
        raise ValueError(f"invalid block/group sizes: {block}/{group_size}")

    tensors: dict[str, torch.Tensor] = {}
    entries: dict[str, dict[str, Any]] = {}
    aliases: dict[str, str] = {}
    seen: dict[int, str] = {}
    reported_names: set[str] = set()
    max_abs_error = 0.0
    max_rmse = 0.0
    max_abs_scale_error = 0.0
    max_scale_rmse = 0.0
    worst_tensor = ""
    canonical_index = 0

    for name, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor) or EXCLUDED_RE.search(name):
            continue
        pointer = tensor.data_ptr()
        if pointer and pointer in seen:
            aliases[name] = seen[pointer]
            continue
        if pointer:
            seen[pointer] = name
        widths_raw = selected_bits.get(name)
        if widths_raw is None:
            raise KeyError(
                f"text tensor {name!r} has no allocation; refusing uncharged passthrough"
            )
        widths = torch.tensor([int(value) for value in widths_raw], dtype=torch.uint8)
        if widths.numel() == 0:
            raise ValueError(f"tensor {name!r} has an empty width selection")
        reported_names.add(name)
        prefix = f"t{canonical_index:04d}"
        canonical_index += 1

        adaptive = _is_adaptive(name, tensor)
        expected_blocks = math.ceil(tensor.shape[0] / block) if adaptive else 1
        if widths.numel() != expected_blocks:
            raise ValueError(
                f"width count for {name} is {widths.numel()}, expected {expected_blocks}"
            )

        if adaptive:
            selector_key = f"{prefix}.selector"
            tensors[selector_key] = widths.contiguous()
            groups: dict[str, dict[str, Any]] = {}
            reconstructed = torch.empty_like(tensor, device="cpu")
            for bit_width in sorted(set(int(value) for value in widths.tolist())):
                ids = _row_ids(widths, bit_width, tensor.shape[0], block)
                selected = tensor.detach().cpu().index_select(0, ids)
                packed = pack_tensor(
                    selected,
                    bit_width,
                    group_size=group_size,
                    scale_normalization=scale_normalization,
                )
                groups[str(bit_width)] = {
                    "rows": int(ids.numel()),
                    "entry": _store_entry(packed, tensors, f"{prefix}.b{bit_width}"),
                }
                unpacked = unpack_tensor(packed).to(reconstructed.dtype)
                reconstructed.index_copy_(0, ids, unpacked)
                if bit_width < 16:
                    ideal = quantize_dequantize(
                        selected,
                        QuantSpec(".*", bit_width, group_size),
                    )
                    scale_delta = ideal.float() - unpacked.float()
                    if scale_delta.numel():
                        max_abs_scale_error = max(
                            max_abs_scale_error, float(scale_delta.abs().max())
                        )
                        max_scale_rmse = max(
                            max_scale_rmse,
                            float(scale_delta.square().mean().sqrt()),
                        )
            entries[name] = {
                "kind": "adaptive_rows",
                "shape": list(tensor.shape),
                "block": block,
                "selector_key": selector_key,
                "groups": groups,
            }
        else:
            bit_width = int(widths[0])
            packed = pack_tensor(
                tensor.detach().cpu(),
                bit_width,
                group_size=group_size,
                scale_normalization=scale_normalization,
            )
            entries[name] = {
                "kind": "tensor",
                "bits": bit_width,
                "entry": _store_entry(packed, tensors, prefix),
            }
            reconstructed = unpack_tensor(packed)
            if bit_width < 16:
                ideal = quantize_dequantize(
                    tensor.detach().cpu(),
                    QuantSpec(".*", bit_width, group_size),
                )
                scale_delta = ideal.float() - reconstructed.float()
                if scale_delta.numel():
                    max_abs_scale_error = max(
                        max_abs_scale_error, float(scale_delta.abs().max())
                    )
                    max_scale_rmse = max(
                        max_scale_rmse,
                        float(scale_delta.square().mean().sqrt()),
                    )

        comparison = tensor
        if reference_state_dict is not None:
            if name not in reference_state_dict:
                raise KeyError(f"reference checkpoint is missing text tensor {name!r}")
            comparison = reference_state_dict[name]
            if tuple(comparison.shape) != tuple(tensor.shape):
                raise ValueError(
                    f"reference shape for {name} is {tuple(comparison.shape)}, "
                    f"expected {tuple(tensor.shape)}"
                )
        delta = comparison.detach().float().cpu() - reconstructed.float().cpu()
        abs_error = float(delta.abs().max()) if delta.numel() else 0.0
        rmse = float(delta.square().mean().sqrt()) if delta.numel() else 0.0
        if abs_error > max_abs_error:
            max_abs_error = abs_error
            worst_tensor = name
        max_rmse = max(max_rmse, rmse)

    unused = set(selected_bits) - reported_names
    if unused:
        preview = ", ".join(sorted(unused)[:8])
        raise KeyError(f"allocation contains {len(unused)} absent tensors: {preview}")

    actual_bytes = tensor_payload_bytes(tensors)
    charged_bytes = int(allocation_report.get("total_bytes", -1))
    if actual_bytes != charged_bytes:
        raise ValueError(
            "physical tensor bytes do not match allocation: "
            f"packed={actual_bytes:,}, charged={charged_bytes:,}"
        )
    selector_bytes = sum(
        tensor.numel() * tensor.element_size()
        for key, tensor in tensors.items()
        if key.endswith(".selector")
    )
    expected_selectors = int(allocation_report.get("selector_bytes", -1))
    if selector_bytes != expected_selectors:
        raise ValueError(
            f"selector bytes {selector_bytes:,} do not match report {expected_selectors:,}"
        )

    report = {
        "format": FORMAT,
        "canonical_tensors": len(entries),
        "aliases": len(aliases),
        "flat_payload_tensors": len(tensors),
        "tensor_bytes": actual_bytes,
        "selector_bytes": selector_bytes,
        "max_abs_repack_error": max_abs_error,
        "max_repack_rmse": max_rmse,
        "max_abs_scale_storage_error": max_abs_scale_error,
        "max_scale_storage_rmse": max_scale_rmse,
        "worst_tensor": worst_tensor,
        "error_reference": (
            "expanded_fake_quant" if reference_state_dict is not None else "packing_source"
        ),
        "row_block": block,
        "group_size": group_size,
        "scale_normalization": scale_normalization,
        "source_budget": int(allocation_report.get("budget", charged_bytes)),
        "source_margin": int(allocation_report.get("margin_bytes", 0)),
    }
    payload = {
        "format": FORMAT,
        "model": allocation_report.get("model"),
        "state_dict": tensors,
        "entries": entries,
        "aliases": aliases,
        "report": report,
    }
    return payload, report


def unpack_block_adaptive_state(payload: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Restore every packed text tensor without loading the base architecture."""
    if payload.get("format") != FORMAT:
        raise ValueError(f"unsupported block-adaptive artifact: {payload.get('format')!r}")
    tensors = payload.get("state_dict")
    entries = payload.get("entries")
    if not isinstance(tensors, dict) or not isinstance(entries, dict):
        raise ValueError("artifact is missing flat state_dict or entries metadata")
    restored: dict[str, torch.Tensor] = {}
    for name, metadata in entries.items():
        kind = metadata.get("kind")
        if kind == "tensor":
            value = unpack_tensor(_load_entry(metadata["entry"], tensors))
        elif kind == "adaptive_rows":
            shape = tuple(int(value) for value in metadata["shape"])
            widths = tensors[metadata["selector_key"]].to(torch.uint8)
            value = torch.empty(shape, dtype=torch.bfloat16)
            for bit_text, group_metadata in metadata["groups"].items():
                bit_width = int(bit_text)
                ids = _row_ids(widths, bit_width, shape[0], int(metadata["block"]))
                if ids.numel() != int(group_metadata["rows"]):
                    raise ValueError(f"row count mismatch while restoring {name} at {bit_width} bits")
                rows = unpack_tensor(_load_entry(group_metadata["entry"], tensors))
                value.index_copy_(0, ids, rows.to(value.dtype))
        else:
            raise ValueError(f"unknown entry kind for {name}: {kind!r}")
        restored[name] = value
    for alias, canonical in payload.get("aliases", {}).items():
        if canonical not in restored:
            raise KeyError(f"alias target is absent: {alias} -> {canonical}")
        restored[alias] = restored[canonical]
    return restored


def save_block_adaptive_artifact(payload: Mapping[str, Any], path: str | Path) -> dict[str, Any]:
    output = Path(path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite artifact: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    torch.save(dict(payload), output)
    report = dict(payload.get("report", {}))
    report.update(
        {
            "disk_bytes": output.stat().st_size,
            "sha256": sha256_file(output),
            "save_seconds": round(time.time() - started, 3),
        }
    )
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(report, indent=2))
    return report


def load_block_adaptive_artifact(path: str | Path) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError(f"unsupported block-adaptive artifact in {path}")
    actual = tensor_payload_bytes(payload.get("state_dict", {}))
    expected = int(payload.get("report", {}).get("tensor_bytes", -1))
    if actual != expected:
        raise ValueError(f"artifact tensor bytes changed: {actual:,} != {expected:,}")
    return payload


def restore_block_adaptive_artifact(
    model_name: str,
    artifact_path: str | Path,
    output_path: str | Path,
    *,
    cache_dir: str | None = None,
) -> dict[str, Any]:
    """Expand a physical artifact into the BF16 HF checkpoint used by evaluation."""
    out = Path(output_path)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"refusing to overwrite restore target: {out}")
    started = time.time()
    payload = load_block_adaptive_artifact(artifact_path)
    restored = unpack_block_adaptive_state(payload)
    model = load_model(
        model_name,
        dtype="bfloat16",
        device_map=None,
        cache_dir=cache_dir,
        multimodal=True,
    )
    targets = model.state_dict()
    with torch.no_grad():
        for name, target in targets.items():
            if EXCLUDED_RE.search(name):
                target.zero_()
                continue
            if name not in restored:
                raise KeyError(f"artifact did not restore text tensor: {name}")
            value = restored[name]
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(
                    f"shape mismatch for {name}: {tuple(value.shape)} != {tuple(target.shape)}"
                )
            target.copy_(value.to(dtype=target.dtype))
    copied = save_checkpoint(model, out, source_model=model_name, cache_dir=cache_dir)
    report = {
        "format": FORMAT,
        "artifact": str(artifact_path),
        "artifact_sha256": sha256_file(artifact_path),
        "tensor_bytes": int(payload["report"]["tensor_bytes"]),
        "restored_text_tensors": len(restored),
        "zeroed_excluded_tensors": sum(1 for name in targets if EXCLUDED_RE.search(name)),
        "auxiliary_files": copied,
        "restore_seconds": round(time.time() - started, 1),
    }
    (out / "block_adaptive_restore.json").write_text(json.dumps(report, indent=2))
    return report
