"""Submission-shaped packing and restoration for the Round 9 Bucket-B artifact.

The calibrated GPTQ checkpoint is an inference diagnostic, not the object the
course grades: modules skipped by GPTQ are still BF16 in that directory.  This
module dequantizes the diagnostic values once, repacks every text parameter at
the target mixed precision, stores only selected embedding rows, and restores a
normal BF16 Hugging Face checkpoint.

The artifact deliberately preserves original tokenizer ids.  The supplied
evaluator copies the original tokenizer into the restored directory, so a dense
id remap would be overwritten and would make prompts invalid.
"""

from __future__ import annotations

import json
import lzma
import re
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from .embedding_predictor import predict_token_rows
from .frontier_physical import (
    unpack_astc_6x6,
    unpack_patch_tiles,
    unpack_slim_2of4,
    unpack_structured_axis,
)
from .model import DEFAULT_MODEL, load_model, load_tokenizer, save_checkpoint
from .pack import (
    pack_bits,
    pack_rows,
    pack_tensor,
    state_dict_bytes,
    unpack_bits,
    unpack_adaptive_codebook,
    unpack_rows,
    unpack_tensor,
)

FORMAT = "eaimath-r09-v1"
ZLIB_MAGIC = b"EAIMATH_ZLIB_V1\n"
LZMA_MAGIC = b"EAIMATH_LZMA_V1\n"
EXCLUDED = re.compile(r"visual|vision_tower|(^|\.)mtp\.")
PROTECTED = re.compile(r"A_log|dt_bias|conv1d|in_proj_a|in_proj_b|norm|bias")
EMBED = re.compile(r"embed_tokens|lm_head")
LINEAR_ATTN = re.compile(r"linear_attn")
FULL_ATTN = re.compile(r"self_attn")
MLP = re.compile(r"\.mlp\.")


def component_and_bits(
    name: str,
    recipe_bits: dict[str, int] | None = None,
) -> tuple[str, int]:
    """Return component and stored width; protected parameters always stay BF16."""
    bits = recipe_bits or {
        "mlp": 3,
        "linear_attn": 3,
        "full_attn": 8,
        "embed": 8,
    }
    if PROTECTED.search(name):
        return "protected", 16
    if EMBED.search(name):
        return "embed", bits["embed"]
    if LINEAR_ATTN.search(name):
        return "linear_attn", bits["linear_attn"]
    if FULL_ATTN.search(name):
        return "full_attn", bits["full_attn"]
    if MLP.search(name):
        return "mlp", bits["mlp"]
    return "other", 16


def _tensor_error(original: torch.Tensor, restored: torch.Tensor) -> tuple[float, float]:
    if original.numel() == 0:
        return 0.0, 0.0
    delta = original.detach().float().cpu() - restored.detach().float().cpu()
    return float(delta.abs().max()), float(delta.square().mean().sqrt())


def read_trace_corpus(
    paths: Iterable[Path],
) -> tuple[list[str], list[str], dict[str, int]]:
    """Read verified train-only problems and completions without mixing their roles."""
    problems: list[str] = []
    completions: list[str] = []
    stats = {"rows": 0, "usable": 0, "bad_json": 0, "characters": 0}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"vocabulary corpus does not exist: {path}")
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                stats["rows"] += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    stats["bad_json"] += 1
                    continue
                problem = str(row.get("problem") or "").strip()
                completion = str(row.get("completion") or row.get("response") or "").strip()
                if not problem or not completion:
                    continue
                if row.get("correct") is False or row.get("finished") is False:
                    continue
                problems.append(problem)
                completions.append(completion)
                stats["usable"] += 1
                stats["characters"] += len(problem) + len(completion)
    if stats["usable"] < 128 or stats["characters"] < 1_000_000:
        raise ValueError(
            "vocabulary ranking needs at least 128 verified traces and 1M characters; "
            f"found {stats['usable']} traces / {stats['characters']:,} characters"
        )
    return problems, completions, stats


def read_trace_texts(paths: Iterable[Path]) -> tuple[list[str], dict[str, int]]:
    """Read disjoint training problems and verified completions for vocab ranking."""
    problems, completions, stats = read_trace_corpus(paths)
    return problems + completions, stats


def _decode_gptq_qzeros(module) -> torch.Tensor:
    """Decode GPTQ v2 zero points without relying on a kernel-private helper.

    Three-bit GPTQ does not have an integer ``pack_factor``: 32 values span
    three 32-bit words, with values 10 and 21 crossing word boundaries.
    GPTQModel's TorchLinear streaming helper uses the ordinary pack-factor path
    and therefore cannot decode this layout.  Its reference dequantizer has the
    special case reproduced here.
    """
    qzeros = module.qzeros.detach().cpu()
    bits = int(module.bits)
    word_bits = int(module.pack_dtype_bits)
    maxq = int(module.maxq)

    if bits in {2, 4, 8}:
        shifts = torch.arange(0, word_bits, bits, dtype=torch.int32).reshape(1, 1, -1)
        zeros = torch.bitwise_right_shift(qzeros.unsqueeze(2), shifts)
        zeros = torch.bitwise_and(zeros, maxq)
    elif bits == 3:
        if word_bits != 32 or qzeros.shape[1] % 3:
            raise RuntimeError(
                "unsupported 3-bit GPTQ zero layout: "
                f"word_bits={word_bits}, qzeros={tuple(qzeros.shape)}"
            )
        shifts = torch.tensor(
            [
                [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 0],
                [0, 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31],
                [0, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 0],
            ],
            dtype=torch.int32,
        ).reshape(1, 1, 3, 12)
        zeros = qzeros.reshape(qzeros.shape[0], qzeros.shape[1] // 3, 3, 1)
        zeros = torch.bitwise_right_shift(zeros.expand(-1, -1, -1, 12), shifts)
        zeros[:, :, 0, 10] = (zeros[:, :, 0, 10] & 0x3) | (
            (zeros[:, :, 1, 0] << 2) & 0x4
        )
        zeros[:, :, 1, 11] = (zeros[:, :, 1, 11] & 0x1) | (
            (zeros[:, :, 2, 0] << 1) & 0x6
        )
        zeros = torch.bitwise_and(zeros, maxq)
        zeros = torch.cat(
            [zeros[:, :, 0, :11], zeros[:, :, 1, 1:12], zeros[:, :, 2, 1:11]],
            dim=2,
        )
    else:
        raise RuntimeError(f"unsupported GPTQ zero-point width: {bits}")

    expected = int(module.scales.numel())
    if zeros.numel() != expected:
        raise RuntimeError(
            "decoded GPTQ zero-point count does not match scales: "
            f"zeros={zeros.numel()}, scales={expected}"
        )
    return zeros.reshape(module.scales.shape).to(torch.int64)


def _capture_gptq_entry(module) -> tuple[dict[str, Any], float, torch.Tensor]:
    """Store GPTQ's exact codes/scales instead of re-quantizing its values."""
    dequantized = module.dequantize_weight().detach().cpu()
    scales = module.scales.detach().cpu().contiguous()
    g_idx = module.g_idx.detach().cpu().long()
    expected_shape = (module.in_features, module.out_features)
    if tuple(dequantized.shape) != expected_shape or g_idx.numel() != module.in_features:
        raise RuntimeError(
            "GPTQ auto-padding was not removed by dequantization: "
            f"weight={tuple(dequantized.shape)}, g_idx={g_idx.numel()}, "
            f"expected={expected_shape}"
        )
    zeros = _decode_gptq_qzeros(module)
    scale_rows = scales.float().index_select(0, g_idx)
    zero_rows = zeros.index_select(0, g_idx)
    codes = torch.round(dequantized.float() / scale_rows + zero_rows.float()).to(torch.int64)
    codes.clamp_(0, 2**module.bits - 1)
    reconstructed = scales.index_select(0, g_idx) * (
        codes - zero_rows
    ).to(scales.dtype)
    target = dequantized.to(torch.bfloat16)
    max_error = float((reconstructed.to(torch.bfloat16) - target).float().abs().max())

    sequential = torch.div(
        torch.arange(module.in_features, dtype=torch.int64),
        module.group_size,
        rounding_mode="floor",
    ).clamp_max(scales.shape[0] - 1)
    zero_flat = zeros.reshape(-1)
    uniform_zero = bool(torch.all(zero_flat == zero_flat[0]))
    entry: dict[str, Any] = {
        "kind": "gptq_codes",
        "packed": torch.from_numpy(pack_bits(codes.numpy().astype(np.uint32), module.bits)),
        "scale": scales,
        "shape": (module.out_features, module.in_features),
        "code_shape": tuple(codes.shape),
        "bits": int(module.bits),
        "group": int(module.group_size),
        "sym": bool(module.sym),
        "dtype": "torch.bfloat16",
        "zero_value": int(zero_flat[0]) if uniform_zero else None,
    }
    if not uniform_zero:
        entry["zero_packed"] = torch.from_numpy(
            pack_bits(zeros.numpy().astype(np.uint32), module.bits)
        )
        entry["zero_shape"] = tuple(zeros.shape)
    if not torch.equal(g_idx, sequential):
        entry["g_idx"] = g_idx.to(torch.int32)
    return entry, max_error, target.T.contiguous()


def unpack_gptq_entry(entry: dict[str, Any]) -> torch.Tensor:
    """Expand an exact code/scale GPTQ entry to its BF16 linear weight."""
    in_features, out_features = tuple(entry["code_shape"])
    count = in_features * out_features
    codes = unpack_bits(entry["packed"].numpy(), entry["bits"], count)
    codes_tensor = torch.from_numpy(codes.astype(np.int16)).reshape(in_features, out_features)
    scales = entry["scale"]
    if entry.get("g_idx") is None:
        g_idx = torch.div(
            torch.arange(in_features, dtype=torch.int64),
            entry["group"],
            rounding_mode="floor",
        ).clamp_max(scales.shape[0] - 1)
    else:
        g_idx = entry["g_idx"].long()
    if entry.get("zero_value") is not None:
        zero_rows = int(entry["zero_value"])
    else:
        zero_shape = tuple(entry["zero_shape"])
        zero_count = int(np.prod(zero_shape))
        zeros = unpack_bits(entry["zero_packed"].numpy(), entry["bits"], zero_count)
        zero_tensor = torch.from_numpy(zeros.astype(np.int16)).reshape(zero_shape)
        zero_rows = zero_tensor.index_select(0, g_idx)
    values = scales.index_select(0, g_idx) * (
        codes_tensor - zero_rows
    ).to(scales.dtype)
    return values.T.contiguous().to(torch.bfloat16)


def dequantize_gptq_model(checkpoint: str | Path):
    """Capture exact GPTQ entries, then replace linears for a normal state dict."""
    import torch.nn as nn
    from gptqmodel import GPTQModel
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.utils.backend import BACKEND

    loaded = GPTQModel.load(
        str(checkpoint),
        backend=BACKEND.GPTQ_TORCH,
        device="cpu",
        trust_remote_code=True,
    )
    model = loaded.model
    named = dict(model.named_modules())
    replaced = 0
    exact_weights: dict[str, dict[str, Any]] = {}
    capture_error = 0.0
    for name, module in list(model.named_modules()):
        if isinstance(module, BaseQuantLinear) and not isinstance(module, TorchLinear):
            raise TypeError(
                f"{name} loaded as {type(module).__name__}; the submission packer "
                "requires BACKEND.GPTQ_TORCH"
            )
        if not isinstance(module, TorchLinear):
            continue
        exact_entry, error, weight = _capture_gptq_entry(module)
        exact_weights[f"{name}.weight"] = exact_entry
        capture_error = max(capture_error, error)
        replacement = nn.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            device="cpu",
            dtype=torch.bfloat16,
        )
        replacement.weight = nn.Parameter(weight)
        if module.bias is not None:
            replacement.bias = nn.Parameter(module.bias.detach().cpu().to(torch.bfloat16))
        parent_name, child_name = name.rsplit(".", 1)
        setattr(named[parent_name], child_name, replacement)
        named[name] = replacement
        replaced += 1
    if replaced == 0:
        raise RuntimeError("no GPTQ TorchLinear modules were found in the source checkpoint")
    return loaded, model, replaced, exact_weights, capture_error


def pack_model_state(
    state_dict: dict[str, torch.Tensor],
    keep_ids: list[int],
    *,
    group_size: int = 128,
    exact_entries: dict[str, dict[str, Any]] | None = None,
    recipe_bits: dict[str, int] | None = None,
    recipe_name: str = "m3l3a8e8",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pack unique text tensors and validate every local round trip."""
    packed: dict[str, dict[str, Any]] = {}
    aliases: dict[str, str] = {}
    seen: dict[int, str] = {}
    groups: dict[str, dict[str, float | int]] = {}
    max_abs_error = 0.0
    max_rmse = 0.0
    worst_tensor = ""
    keep_tensor = torch.tensor(keep_ids, dtype=torch.int64)
    exact_entries = exact_entries or {}

    for index, (name, tensor) in enumerate(state_dict.items(), 1):
        if EXCLUDED.search(name) or not isinstance(tensor, torch.Tensor):
            continue
        pointer = tensor.data_ptr()
        if pointer and pointer in seen:
            aliases[name] = seen[pointer]
            continue
        if pointer:
            seen[pointer] = name

        component, bits = component_and_bits(name, recipe_bits)
        if name in exact_entries:
            entry = exact_entries[name]
            restored = unpack_gptq_entry(entry)
            original = tensor.detach().cpu()
        elif component == "embed" and tensor.ndim == 2 and tensor.shape[0] > len(keep_ids):
            entry = pack_rows(tensor, keep_tensor, bits, group_size=group_size)
            restored = unpack_rows(entry, fill="zero").index_select(0, keep_tensor)
            original = tensor.detach().cpu().index_select(0, keep_tensor)
        else:
            entry = pack_tensor(tensor, bits, group_size=group_size)
            restored = unpack_tensor(entry)
            original = tensor.detach().cpu()
        abs_error, rmse = _tensor_error(original, restored)
        if abs_error > max_abs_error:
            max_abs_error = abs_error
            worst_tensor = name
        max_rmse = max(max_rmse, rmse)
        packed[name] = entry

        group = groups.setdefault(
            component,
            {"tensors": 0, "source_parameters": 0, "stored_bytes": 0, "bits": bits},
        )
        group["tensors"] = int(group["tensors"]) + 1
        group["source_parameters"] = int(group["source_parameters"]) + tensor.numel()
        group["stored_bytes"] = int(group["stored_bytes"]) + state_dict_bytes({name: entry})
        if index % 100 == 0:
            print(f"  packed through state tensor {index}/{len(state_dict)}: {name}")

    if not packed:
        raise RuntimeError("source state dict yielded no text tensors")
    if not any(entry["kind"].endswith("_rows") for entry in packed.values()):
        raise RuntimeError("embedding row packing was not applied")
    missing_exact = sorted(set(exact_entries) - set(packed))
    if missing_exact:
        raise RuntimeError(f"{len(missing_exact)} captured GPTQ weights were not packed: {missing_exact[:3]}")

    report = {
        "format": FORMAT,
        "recipe": recipe_name,
        "recipe_bits": recipe_bits,
        "group_size": group_size,
        "vocab_size": len(keep_ids),
        "packed_tensors": len(packed),
        "aliases": len(aliases),
        "tensor_bytes": state_dict_bytes(packed),
        "groups": groups,
        "max_abs_repack_error": max_abs_error,
        "max_repack_rmse": max_rmse,
        "worst_tensor": worst_tensor,
    }
    payload = {
        "format": FORMAT,
        "recipe": recipe_name,
        "group_size": group_size,
        "keep_ids": keep_tensor.to(torch.int32),
        "state_dict": packed,
        "aliases": aliases,
        "report": report,
    }
    return payload, report


def add_input_embedding_extension(
    payload: dict[str, Any],
    source_weight: torch.Tensor,
    input_ids: Iterable[int],
    *,
    bits: int,
    group_size: int = 128,
) -> dict[str, Any]:
    """Store extra input-only rows while retaining the smaller output allow-set."""
    output_ids = set(int(value) for value in payload["keep_ids"].tolist())
    input_set = set(int(value) for value in input_ids)
    if not output_ids.issubset(input_set):
        raise ValueError("input vocabulary must contain every output token id")
    extra = sorted(input_set - output_ids)
    if not extra:
        raise ValueError("input extension has no rows beyond the output vocabulary")
    row_names = [
        name
        for name, entry in payload["state_dict"].items()
        if entry["kind"] in {"quant_rows", "raw_rows"}
    ]
    if len(row_names) != 1:
        raise ValueError(f"expected one canonical row-packed embedding, found {row_names}")
    entry = pack_rows(
        source_weight,
        torch.tensor(extra, dtype=torch.int64),
        bits,
        group_size=group_size,
    )
    extension = {
        "target": row_names[0],
        "entry": entry,
        "bits": bits,
        "output_vocab_size": len(output_ids),
        "input_vocab_size": len(input_set),
        "extra_rows": len(extra),
    }
    payload["input_embedding_extension"] = extension
    extension_bytes = state_dict_bytes({"input_embedding_extension": entry})
    payload["report"]["tensor_bytes"] += extension_bytes
    payload["report"]["output_vocab_size"] = len(output_ids)
    payload["report"]["input_vocab_size"] = len(input_set)
    payload["report"]["input_extension_bits"] = bits
    payload["report"]["input_extension_rows"] = len(extra)
    payload["report"]["input_extension_bytes"] = extension_bytes
    return extension


def save_artifact(
    payload: dict[str, Any],
    output_path: Path,
    *,
    lossless_codec: str = "none",
    zlib_level: int = 6,
    lzma_preset: int = 6,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {output_path}")
    if lossless_codec not in {"none", "zlib", "lzma"}:
        raise ValueError(f"unsupported lossless artifact codec: {lossless_codec}")
    raw_disk_bytes = None
    if lossless_codec == "none":
        torch.save(payload, output_path)
    else:
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".raw",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
            torch.save(payload, temporary_path)
            raw_disk_bytes = temporary_path.stat().st_size
            compressor = (
                zlib.compressobj(level=zlib_level)
                if lossless_codec == "zlib"
                else lzma.LZMACompressor(preset=lzma_preset)
            )
            magic = ZLIB_MAGIC if lossless_codec == "zlib" else LZMA_MAGIC
            with temporary_path.open("rb") as source, output_path.open("xb") as target:
                target.write(magic)
                while block := source.read(8 * 1024 * 1024):
                    target.write(compressor.compress(block))
                target.write(compressor.flush())
        except Exception:
            if output_path.exists():
                output_path.unlink()
            raise
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
    disk_bytes = output_path.stat().st_size
    report = {
        **payload["report"],
        "artifact_path": str(output_path),
        "disk_bytes": disk_bytes,
        "lossless_codec": lossless_codec,
    }
    if raw_disk_bytes is not None:
        report.update(
            {
                "raw_artifact_bytes": raw_disk_bytes,
                "lossless_savings_bytes": raw_disk_bytes - disk_bytes,
                "codec_level": zlib_level if lossless_codec == "zlib" else lzma_preset,
            }
        )
        if lossless_codec == "zlib":
            report["zlib_level"] = zlib_level
        else:
            report["lzma_preset"] = lzma_preset
    output_path.with_suffix(output_path.suffix + ".json").write_text(json.dumps(report, indent=2))
    return report


def load_artifact(path: str | Path) -> dict[str, Any]:
    artifact = Path(path)
    with artifact.open("rb") as source:
        magic = source.read(len(ZLIB_MAGIC))
        if magic in {ZLIB_MAGIC, LZMA_MAGIC}:
            decompressor = zlib.decompressobj() if magic == ZLIB_MAGIC else lzma.LZMADecompressor()
            # Keep the restored stream beside the artifact so a multi-GB load
            # cannot unexpectedly exhaust a small system /tmp partition.
            with tempfile.TemporaryFile(dir=artifact.parent) as restored:
                while block := source.read(8 * 1024 * 1024):
                    restored.write(decompressor.decompress(block))
                if magic == ZLIB_MAGIC:
                    restored.write(decompressor.flush())
                if not decompressor.eof:
                    codec = "zlib" if magic == ZLIB_MAGIC else "lzma"
                    raise ValueError(f"truncated {codec} artifact: {path}")
                restored.seek(0)
                payload = torch.load(restored, map_location="cpu", weights_only=False)
        else:
            source.seek(0)
            payload = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError(f"unsupported artifact format in {path}")
    return payload


def restore_artifact(
    model_name: str,
    artifact_path: str | Path,
    output_path: str | Path,
    *,
    embedding_fill: str = "zero",
    cache_dir: str | None = None,
) -> dict[str, Any]:
    """Expand the artifact into the evaluator's required full BF16 checkpoint."""
    if embedding_fill not in {"zero", "mean", "token", "base"}:
        raise ValueError("embedding_fill must be zero, mean, token, or base")
    out = Path(output_path)
    if out.exists():
        if not out.is_dir() or any(out.iterdir()):
            raise FileExistsError(f"refusing to overwrite restore target: {out}")

    payload = load_artifact(artifact_path)
    started = time.time()
    model = load_model(
        model_name,
        dtype="bfloat16",
        device_map=None,
        cache_dir=cache_dir,
        multimodal=True,
    )
    targets = model.state_dict()
    restored_names: set[str] = set()
    token_prediction = None
    if embedding_fill == "token":
        predictor = payload.get("embedding_predictor")
        if predictor is None:
            raise ValueError("artifact has no token-string embedding predictor")
        tokenizer = load_tokenizer(model_name, cache_dir=cache_dir)
        token_prediction = predict_token_rows(predictor, tokenizer)

    with torch.no_grad():
        for name, entry in payload["state_dict"].items():
            if name not in targets:
                raise KeyError(f"artifact tensor is absent from base architecture: {name}")
            if entry["kind"] == "gptq_codes":
                value = unpack_gptq_entry(entry)
            elif entry["kind"] == "adaptive_codebook":
                value = unpack_adaptive_codebook(entry)
            elif entry["kind"] == "astc_6x6":
                value = unpack_astc_6x6(entry)
            elif entry["kind"] == "slim_2of4":
                value = unpack_slim_2of4(entry)
            elif entry["kind"] == "patch_tiles":
                value = unpack_patch_tiles(entry)
            elif entry["kind"] == "structured_axis":
                value = unpack_structured_axis(entry)
            elif entry["kind"] in {"quant_rows", "raw_rows"}:
                if embedding_fill == "base":
                    selected_entry = {
                        **entry,
                        "kind": "quant" if entry["kind"] == "quant_rows" else "raw",
                    }
                    selected = unpack_tensor(selected_entry)
                    value = targets[name].detach().cpu().clone()
                    value.index_copy_(0, entry["row_ids"].long(), selected)
                elif embedding_fill == "token":
                    if token_prediction is None or tuple(token_prediction.shape) != tuple(
                        entry["full_shape"]
                    ):
                        raise RuntimeError(
                            "token prediction shape does not match row-packed embedding: "
                            f"prediction={None if token_prediction is None else tuple(token_prediction.shape)}, "
                            f"expected={tuple(entry['full_shape'])}"
                        )
                    selected_entry = {
                        **entry,
                        "kind": "quant" if entry["kind"] == "quant_rows" else "raw",
                    }
                    selected = unpack_tensor(selected_entry)
                    value = token_prediction.clone()
                    value.index_copy_(0, entry["row_ids"].long(), selected)
                else:
                    value = unpack_rows(entry, fill=embedding_fill)
            else:
                value = unpack_tensor(entry)
            extension = payload.get("input_embedding_extension")
            if extension is not None and extension.get("target") == name:
                extension_entry = extension["entry"]
                dense_entry = {
                    **extension_entry,
                    "kind": "quant"
                    if extension_entry["kind"] == "quant_rows"
                    else "raw",
                }
                extra_values = unpack_tensor(dense_entry)
                value.index_copy_(0, extension_entry["row_ids"].long(), extra_values)
            targets[name].copy_(value.to(dtype=targets[name].dtype))
            restored_names.add(name)

        for alias, canonical in payload["aliases"].items():
            if alias not in targets or canonical not in targets:
                raise KeyError(f"artifact alias cannot be resolved: {alias} -> {canonical}")
            if targets[alias].data_ptr() != targets[canonical].data_ptr():
                targets[alias].copy_(targets[canonical])
            restored_names.add(alias)

    missing_text = [
        name
        for name in targets
        if not EXCLUDED.search(name) and name not in restored_names
    ]
    if missing_text:
        preview = ", ".join(missing_text[:8])
        raise RuntimeError(f"artifact did not restore {len(missing_text)} text tensors: {preview}")

    copied = save_checkpoint(model, out, source_model=model_name, cache_dir=cache_dir)
    keep = set(int(token_id) for token_id in payload["keep_ids"].tolist())
    original_vocab = max(
        int(entry["full_shape"][0])
        for entry in payload["state_dict"].values()
        if entry["kind"] in {"quant_rows", "raw_rows"}
    )
    suppressed = [token_id for token_id in range(original_vocab) if token_id not in keep]
    try:
        generation_config = model.generation_config
        generation_config.suppress_tokens = suppressed
        generation_config.save_pretrained(out)
    except Exception as exc:  # noqa: BLE001 - explicit manifest still records the failure
        raise RuntimeError(f"could not save suppress_tokens generation config: {exc}") from exc

    report = {
        "format": FORMAT,
        "artifact": str(artifact_path),
        "model_name": model_name,
        "embedding_fill": embedding_fill,
        "submission_valid": embedding_fill in {"zero", "mean", "token"},
        "restored_text_tensors": len(restored_names),
        "suppressed_tokens": len(suppressed),
        "kept_tokens": len(keep),
        "input_vocab_size": payload.get("report", {}).get("input_vocab_size", len(keep)),
        "auxiliary_files": copied,
        "restore_seconds": round(time.time() - started, 1),
    }
    (out / "artifact_restore.json").write_text(json.dumps(report, indent=2))
    (out / "keep_ids.json").write_text(json.dumps(sorted(keep)))
    return report


def default_model() -> str:
    """Small indirection retained for the standalone submission wrapper."""
    return DEFAULT_MODEL
