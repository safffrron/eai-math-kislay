"""Training-free extreme weight compression primitives for Bucket A.

The functions in this module produce dense BF16 values for ordinary Hugging
Face/vLLM evaluation while accounting for the compact representation that
would be stored in a submission artifact.  They deliberately avoid custom
inference kernels: Round 11 asks which representation still reasons, not which
kernel is fastest.

Three representation families are implemented:

* binary and ternary scalar grids with one BF16 scale per group;
* binary grids with a fixed number of exact sparse residuals per group;
* residual vector codebooks (an intentionally small AQLM-style screen).

The vector-codebook implementation is not claimed to reproduce AQLM.  AQLM
jointly optimizes block outputs and codebooks; this is a deterministic,
weight-only cold-start test that tells us whether paying for that optimization
is justified on Qwen3.5's hybrid architecture.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass, replace
from typing import Any, Sequence

import torch

from .model import BUDGET_GROUPS
from .quantize import EXCLUDED, PROTECTED, QuantSpec, quantize_dequantize


@dataclass(frozen=True)
class ExtremeSpec:
    kind: str
    group_size: int = 256
    outliers: int = 0
    vector_dim: int = 8
    codebooks: int = 0
    codebook_size: int = 16
    kmeans_iterations: int = 4
    kmeans_samples: int = 32_768
    assign_chunk: int = 65_536
    rank: int = 0


def _component(name: str) -> str:
    for group, pattern in BUDGET_GROUPS:
        if re.search(pattern, name):
            return group
    return "other"


def _seed_for(name: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**31)


def _grouped(weight: torch.Tensor, group_size: int) -> tuple[torch.Tensor, tuple[int, ...]]:
    shape = tuple(weight.shape)
    width = shape[-1]
    if group_size <= 0 or width % group_size:
        group_size = width
    return weight.reshape(-1, group_size).float(), shape


def _normalized_fwht(values: torch.Tensor) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform over the last dimension.

    The transform is its own inverse and fixed by shape, so a submission stores
    no transform matrix. This is the transform-coding analogue of using a DCT
    before scalar quantization, but every operation is an add/subtract and all
    power-of-two Qwen group widths are supported.
    """
    width = values.shape[-1]
    if width < 1 or width & (width - 1):
        raise ValueError(f"Hadamard width must be a power of two, found {width}")
    # ``float().contiguous()`` can alias an already-contiguous float input.
    # The butterfly is in-place, so clone to keep this a pure transform.
    output = values.float().contiguous().clone()
    stride = 1
    while stride < width:
        blocks = output.reshape(-1, width // (2 * stride), 2, stride)
        left = blocks[:, :, 0, :].clone()
        right = blocks[:, :, 1, :].clone()
        blocks[:, :, 0, :] = left + right
        blocks[:, :, 1, :] = left - right
        output = blocks.reshape(values.shape)
        stride *= 2
    return output / math.sqrt(width)


def _hadamard_quantize(weight: torch.Tensor, spec: ExtremeSpec) -> tuple[torch.Tensor, int]:
    """Transform-code independent groups and invert to dense evaluation values."""
    base_kind = spec.kind.removeprefix("hadamard_")
    if base_kind == spec.kind:
        raise ValueError(f"not a Hadamard spec: {spec.kind}")
    groups, shape = _grouped(weight, spec.group_size)
    if groups.shape[-1] & (groups.shape[-1] - 1):
        raise ValueError("Hadamard transform requires a power-of-two effective group")
    coefficients = _normalized_fwht(groups)
    base_spec = replace(spec, kind=base_kind, group_size=groups.shape[-1])
    if base_kind == "binary":
        coded = _binary(coefficients, base_spec)
        codebook_values = 0
    elif base_kind == "ternary":
        coded = _ternary(coefficients, base_spec)
        codebook_values = 0
    elif base_kind == "sparse_binary":
        coded = _sparse_binary(coefficients, base_spec)
        codebook_values = 0
    elif base_kind.startswith("int"):
        bits = int(base_kind.removeprefix("int"))
        coded = quantize_dequantize(
            coefficients,
            QuantSpec(pattern=".*", bits=bits, group_size=groups.shape[-1]),
        )
        codebook_values = 0
    else:
        raise ValueError(f"unsupported Hadamard coefficient codec: {base_kind}")
    restored = _normalized_fwht(coded).reshape(shape).to(weight.dtype)
    return restored, codebook_values


def _binary(weight: torch.Tensor, spec: ExtremeSpec) -> torch.Tensor:
    groups, shape = _grouped(weight, spec.group_size)
    scale = groups.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
    signs = torch.where(groups >= 0, 1.0, -1.0)
    return (signs * scale).reshape(shape).to(weight.dtype)


def _ternary(weight: torch.Tensor, spec: ExtremeSpec) -> torch.Tensor:
    """MSE-select a symmetric ternary threshold independently per group."""
    groups, shape = _grouped(weight, spec.group_size)
    magnitude = groups.abs()
    mean_abs = magnitude.mean(dim=1, keepdim=True).clamp_min(1e-8)
    best = torch.zeros_like(groups)
    best_error = torch.full(
        (groups.shape[0], 1), float("inf"), device=groups.device, dtype=groups.dtype
    )
    # A compact grid is enough for a diagnostic and avoids training on eval data.
    for multiplier in (0.35, 0.45, 0.55, 0.65, 0.75, 0.90):
        mask = magnitude >= mean_abs * multiplier
        count = mask.sum(dim=1, keepdim=True).clamp_min(1)
        scale = (magnitude * mask).sum(dim=1, keepdim=True) / count
        candidate = torch.sign(groups) * mask * scale
        error = (groups - candidate).square().mean(dim=1, keepdim=True)
        improve = error < best_error
        best = torch.where(improve, candidate, best)
        best_error = torch.where(improve, error, best_error)
    return best.reshape(shape).to(weight.dtype)


def _activation_weighted_ternary(
    weight: torch.Tensor,
    spec: ExtremeSpec,
    importance: torch.Tensor | None,
) -> torch.Tensor:
    """Ternarize against diagonal activation covariance instead of weight MSE."""
    if importance is None or weight.ndim != 2 or importance.numel() != weight.shape[-1]:
        return _ternary(weight, replace(spec, kind="ternary"))
    groups, shape = _grouped(weight, spec.group_size)
    group = groups.shape[-1]
    coordinate_weight = importance.detach().float().clamp_min(0)
    coordinate_weight = coordinate_weight / coordinate_weight.mean().clamp_min(1e-12)
    weights = coordinate_weight.reshape(1, -1).expand(shape[0], -1).reshape(-1, group)
    magnitude = groups.abs()
    mean_abs = (magnitude * weights).sum(dim=1, keepdim=True) / weights.sum(
        dim=1, keepdim=True
    ).clamp_min(1e-12)
    best = torch.zeros_like(groups)
    best_error = torch.full(
        (groups.shape[0], 1), float("inf"), device=groups.device, dtype=groups.dtype
    )
    for multiplier in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.90, 1.10):
        mask = magnitude >= mean_abs * multiplier
        selected_weight = weights * mask
        scale = (magnitude * selected_weight).sum(dim=1, keepdim=True) / selected_weight.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-12)
        candidate = torch.sign(groups) * mask * scale
        error = ((groups - candidate).square() * weights).sum(dim=1, keepdim=True)
        improve = error < best_error
        best = torch.where(improve, candidate, best)
        best_error = torch.where(improve, error, best_error)
    return best.reshape(shape).to(weight.dtype)


def _sigma_delta_ternary(
    weight: torch.Tensor,
    spec: ExtremeSpec,
    importance: torch.Tensor | None,
) -> torch.Tensor:
    """First-order error-feedback ternary in activation-energy order.

    Coordinates with lower observed energy are visited first, allowing their
    quantization residue to influence later, more important coordinates. The
    traversal is reconstructed from the same train-only sensitivity vector, so
    it requires no stored permutation or side information.
    """
    if importance is None or weight.ndim != 2 or importance.numel() != weight.shape[-1]:
        return _ternary(weight, replace(spec, kind="ternary"))
    groups, shape = _grouped(weight, spec.group_size)
    group = groups.shape[-1]
    column_groups = shape[-1] // group
    energy = importance.detach().float().clamp_min(0).reshape(column_groups, group)
    order = energy.argsort(dim=1).repeat(shape[0], 1).to(groups.device)
    ordinary = _ternary(weight, replace(spec, kind="ternary")).reshape_as(groups).float()
    scale = ordinary.abs().amax(dim=1).clamp_min(1e-8)
    output = torch.zeros_like(groups)
    feedback = torch.zeros(groups.shape[0], device=groups.device, dtype=groups.dtype)
    rows = torch.arange(groups.shape[0], device=groups.device)
    for step in range(group):
        index = order[:, step]
        value = groups[rows, index] + feedback
        quantized = torch.where(
            value > scale * 0.5,
            scale,
            torch.where(value < -scale * 0.5, -scale, torch.zeros_like(value)),
        )
        output[rows, index] = quantized
        feedback = value - quantized
    return output.reshape(shape).to(weight.dtype)


def _structured_residual_ternary(
    weight: torch.Tensor,
    spec: ExtremeSpec,
    *,
    seed: int,
) -> tuple[torch.Tensor, int]:
    """Preserve a low-rank subspace and ternarize only the residual."""
    if weight.ndim != 2 or spec.rank < 1:
        raise ValueError("srr_ternary requires a matrix and rank >= 1")
    rank = min(spec.rank, min(weight.shape))
    target = weight.float()
    devices = [target.device.index or 0] if target.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if target.is_cuda:
            torch.cuda.manual_seed_all(seed)
        u, singular, v = torch.svd_lowrank(
            target,
            q=min(rank + 4, min(target.shape)),
            niter=2,
        )
    left = u[:, :rank] * singular[:rank]
    right = v[:, :rank].T
    residual = target - left @ right
    coded = _ternary(residual, replace(spec, kind="ternary"))
    # BF16 left/right factors are the complete side information.
    factor_values = rank * (weight.shape[0] + weight.shape[1])
    return (coded.float() + left @ right).to(weight.dtype), factor_values


def _sparse_binary(weight: torch.Tensor, spec: ExtremeSpec) -> torch.Tensor:
    """Binary base plus exact, fixed-rate residual exceptions in each group."""
    groups, shape = _grouped(weight, spec.group_size)
    if not 0 < spec.outliers < groups.shape[1]:
        raise ValueError("sparse_binary requires 0 < outliers < group_size")

    first_scale = groups.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
    first = torch.where(groups >= 0, first_scale, -first_scale)
    indices = (groups - first).abs().topk(spec.outliers, dim=1).indices
    residual_mask = torch.zeros_like(groups, dtype=torch.bool)
    residual_mask.scatter_(1, indices, True)

    base_mask = ~residual_mask
    scale = (
        (groups.abs() * base_mask).sum(dim=1, keepdim=True)
        / base_mask.sum(dim=1, keepdim=True).clamp_min(1)
    ).clamp_min(1e-8)
    output = torch.where(groups >= 0, scale, -scale)
    output[residual_mask] = groups[residual_mask]
    return output.reshape(shape).to(weight.dtype)


def _assign(points: torch.Tensor, centers: torch.Tensor, chunk: int) -> torch.Tensor:
    assignments = []
    center_norm = centers.square().sum(dim=1).unsqueeze(0)
    for start in range(0, points.shape[0], chunk):
        block = points[start : start + chunk]
        distances = block.square().sum(dim=1, keepdim=True) + center_norm
        distances.addmm_(block, centers.T, beta=1.0, alpha=-2.0)
        assignments.append(distances.argmin(dim=1))
    return torch.cat(assignments)


def _fit_codebook(
    points: torch.Tensor,
    *,
    size: int,
    iterations: int,
    max_samples: int,
    chunk: int,
    seed: int,
) -> torch.Tensor:
    if points.shape[0] < size:
        raise ValueError(f"need at least {size} vectors, found {points.shape[0]}")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    if points.shape[0] > max_samples:
        # randperm(points.shape[0]) would allocate gigabytes for the largest
        # MLP matrices. Sampling with replacement keeps this bounded at O(sample).
        sample_idx = torch.randint(
            points.shape[0], (max_samples,), generator=generator
        )
        sample = points.index_select(0, sample_idx.to(points.device))
    else:
        sample = points
    init_idx = torch.randperm(sample.shape[0], generator=generator)[:size]
    centers = sample.index_select(0, init_idx.to(sample.device)).clone()

    for _ in range(iterations):
        assignment = _assign(sample, centers, chunk)
        sums = torch.zeros_like(centers)
        sums.index_add_(0, assignment, sample)
        counts = torch.bincount(assignment, minlength=size).to(sample.dtype).unsqueeze(1)
        nonempty = counts.squeeze(1) > 0
        centers[nonempty] = sums[nonempty] / counts[nonempty]
    return centers


def _vector_additive(
    weight: torch.Tensor, spec: ExtremeSpec, *, seed: int
) -> tuple[torch.Tensor, int]:
    if spec.codebooks < 1:
        raise ValueError("vector quantization requires at least one codebook")
    if spec.codebook_size < 2 or spec.codebook_size & (spec.codebook_size - 1):
        raise ValueError("codebook_size must be a power of two")

    original_shape = tuple(weight.shape)
    flat = weight.float().reshape(-1)
    padding = (-flat.numel()) % spec.vector_dim
    if padding:
        flat = torch.nn.functional.pad(flat, (0, padding))
    points = flat.reshape(-1, spec.vector_dim)
    residual = points.clone()
    reconstructed = torch.zeros_like(points)
    codebook_values = 0

    for book in range(spec.codebooks):
        centers = _fit_codebook(
            residual,
            size=spec.codebook_size,
            iterations=spec.kmeans_iterations,
            max_samples=spec.kmeans_samples,
            chunk=spec.assign_chunk,
            seed=seed + book * 104_729,
        )
        assignment = _assign(residual, centers, spec.assign_chunk)
        contribution = centers.index_select(0, assignment)
        reconstructed.add_(contribution)
        residual.sub_(contribution)
        codebook_values += centers.numel()

    restored = reconstructed.reshape(-1)[: weight.numel()].reshape(original_shape)
    return restored.to(weight.dtype), codebook_values


def _representation_bits(
    numel: int, spec: ExtremeSpec, *, codebook_values: int = 0
) -> int:
    if spec.kind.startswith("hadamard_"):
        # The fixed normalized transform is reconstructed from group width and
        # costs no payload bytes. Only its coefficient codec is charged.
        return _representation_bits(
            numel,
            replace(spec, kind=spec.kind.removeprefix("hadamard_")),
            codebook_values=codebook_values,
        )
    if spec.kind == "aw_ternary":
        return _representation_bits(
            numel, replace(spec, kind="ternary"), codebook_values=codebook_values
        )
    if spec.kind == "sigma_ternary":
        return _representation_bits(
            numel, replace(spec, kind="ternary"), codebook_values=codebook_values
        )
    if spec.kind == "binary":
        groups = math.ceil(numel / spec.group_size)
        return numel + groups * 16
    if spec.kind == "ternary":
        # Five base-3 digits fit in one byte. Account in independently packed groups.
        groups = math.ceil(numel / spec.group_size)
        trit_bytes = groups * math.ceil(spec.group_size / 5)
        return trit_bytes * 8 + groups * 16
    if spec.kind == "sparse_binary":
        groups = math.ceil(numel / spec.group_size)
        position_bits = math.ceil(math.log2(spec.group_size))
        return numel + groups * (16 + spec.outliers * (16 + position_bits))
    if spec.kind == "vector":
        vectors = math.ceil(numel / spec.vector_dim)
        index_bits = int(math.log2(spec.codebook_size))
        return vectors * index_bits * spec.codebooks + codebook_values * 16
    if spec.kind.startswith("int"):
        bits = int(spec.kind.removeprefix("int"))
        groups = math.ceil(numel / spec.group_size)
        return numel * bits + groups * 16
    if spec.kind == "bf16":
        return numel * 16
    raise ValueError(f"unknown extreme quantizer kind: {spec.kind}")


def quantize_tensor(
    weight: torch.Tensor,
    spec: ExtremeSpec,
    *,
    seed: int,
    importance: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, dict[str, Any]]:
    factor_values = 0
    if spec.kind.startswith("hadamard_"):
        restored, codebook_values = _hadamard_quantize(weight, spec)
    elif spec.kind == "binary":
        restored = _binary(weight, spec)
        codebook_values = 0
    elif spec.kind == "ternary":
        restored = _ternary(weight, spec)
        codebook_values = 0
    elif spec.kind == "aw_ternary":
        restored = _activation_weighted_ternary(weight, spec, importance)
        codebook_values = 0
    elif spec.kind == "sigma_ternary":
        restored = _sigma_delta_ternary(weight, spec, importance)
        codebook_values = 0
    elif spec.kind == "srr_ternary":
        restored, factor_values = _structured_residual_ternary(weight, spec, seed=seed)
        codebook_values = 0
    elif spec.kind == "sparse_binary":
        restored = _sparse_binary(weight, spec)
        codebook_values = 0
    elif spec.kind == "vector":
        restored, codebook_values = _vector_additive(weight, spec, seed=seed)
    elif spec.kind.startswith("int"):
        bits = int(spec.kind.removeprefix("int"))
        restored = quantize_dequantize(
            weight, QuantSpec(pattern=".*", bits=bits, group_size=spec.group_size)
        )
        codebook_values = 0
    elif spec.kind == "bf16":
        restored = weight
        codebook_values = 0
    else:
        raise ValueError(f"unknown extreme quantizer kind: {spec.kind}")

    delta = weight.float() - restored.float()
    denominator = weight.float().square().sum().sqrt().clamp_min(1e-12)
    info = {
        "relative_weight_error": float(delta.square().sum().sqrt() / denominator),
        "max_abs_error": float(delta.abs().max()),
        "codebook_values": codebook_values,
        "factor_values": factor_values,
        "activation_weighted": spec.kind == "aw_ternary" and importance is not None,
        "error_feedback": spec.kind == "sigma_ternary" and importance is not None,
    }
    if spec.kind == "srr_ternary":
        bits = _representation_bits(
            weight.numel(), replace(spec, kind="ternary"), codebook_values=0
        ) + factor_values * 16
    else:
        bits = _representation_bits(weight.numel(), spec, codebook_values=codebook_values)
    return restored, bits, info


def apply_extreme_recipe(
    model: torch.nn.Module,
    specs: dict[str, ExtremeSpec],
    *,
    device: str,
    stored_vocab_rows: int,
    stored_vocab_ids: Sequence[int] | None = None,
    input_second_moments: dict[str, torch.Tensor] | None = None,
    seed: int = 6013,
) -> dict[str, Any]:
    """Quantize the text model in place and return physical representation accounting."""
    excluded = re.compile(EXCLUDED)
    protected = re.compile(PROTECTED.pattern)
    seen: set[int] = set()
    tensors: list[dict[str, Any]] = []
    component_bits: dict[str, int] = {}
    component_params: dict[str, int] = {}
    total_bits = 0
    total_counted_params = 0
    weighted_squared_error = 0.0
    weighted_squared_norm = 0.0
    vocab_ids = None
    sensitivity_hits = 0
    if stored_vocab_ids is not None:
        vocab_ids = torch.tensor(sorted(set(int(value) for value in stored_vocab_ids)))
        if vocab_ids.numel() != stored_vocab_rows:
            raise ValueError(
                "stored_vocab_ids must contain exactly stored_vocab_rows unique ids: "
                f"ids={vocab_ids.numel()}, rows={stored_vocab_rows}"
            )

    with torch.no_grad():
        for name, param in model.named_parameters():
            if excluded.search(name):
                continue
            pointer = param.data_ptr()
            if pointer in seen:
                continue
            seen.add(pointer)

            component = _component(name)
            spec = ExtremeSpec("bf16") if protected.search(name) else specs.get(
                component, ExtremeSpec("bf16")
            )
            target = param.data.to(device) if spec.kind != "bf16" else param.data
            original = target.float()
            module_name = name.removesuffix(".weight")
            importance = None
            if input_second_moments is not None and module_name in input_second_moments:
                importance = input_second_moments[module_name].to(target.device)
                sensitivity_hits += 1
            restored, bits, info = quantize_tensor(
                target,
                spec,
                seed=_seed_for(name, seed),
                importance=importance,
            )
            if component == "embed" and param.ndim == 2 and stored_vocab_rows < param.shape[0]:
                if vocab_ids is None:
                    raise ValueError(
                        "a compact embedding claim requires exact stored_vocab_ids; "
                        "output masking alone does not reconstruct omitted input rows"
                    )
                if int(vocab_ids[0]) < 0 or int(vocab_ids[-1]) >= param.shape[0]:
                    raise ValueError("stored vocabulary ids are outside the embedding table")
                keep_mask = torch.zeros(param.shape[0], dtype=torch.bool, device=restored.device)
                keep_mask[vocab_ids.to(restored.device)] = True
                restored[~keep_mask] = 0
            if spec.kind != "bf16" or (
                component == "embed" and param.ndim == 2 and stored_vocab_rows < param.shape[0]
            ):
                param.data.copy_(restored.to(param.device))

            counted_params = param.numel()
            # The physical A artifact will store selected original-id rows only.
            # Quantize the full table for an input-compatible diagnostic, but do
            # not charge rows that the compact representation omits.
            if component == "embed" and param.ndim == 2:
                counted_params = min(stored_vocab_rows, param.shape[0]) * param.shape[1]
                ratio = counted_params / param.numel()
                bits = math.ceil(bits * ratio)

            component_bits[component] = component_bits.get(component, 0) + bits
            component_params[component] = component_params.get(component, 0) + counted_params
            total_bits += bits
            total_counted_params += counted_params
            weighted_squared_error += float((original - restored.float()).square().sum())
            weighted_squared_norm += float(original.square().sum())
            tensors.append(
                {
                    "name": name,
                    "component": component,
                    "shape": list(param.shape),
                    "spec": asdict(spec),
                    "counted_params": counted_params,
                    "representation_bytes": math.ceil(bits / 8),
                    **info,
                }
            )

    return {
        "format": "eaimath-extreme-screen-v1",
        "stored_vocab_rows": stored_vocab_rows,
        "omitted_embedding_rows_zeroed": vocab_ids is not None,
        "total_params_in_representation": total_counted_params,
        "total_bytes": math.ceil(total_bits / 8),
        "total_gb": total_bits / 8e9,
        "effective_bits_per_weight": total_bits / total_counted_params,
        "relative_weight_error": math.sqrt(weighted_squared_error / weighted_squared_norm),
        "component_bytes": {name: math.ceil(bits / 8) for name, bits in component_bits.items()},
        "component_params": component_params,
        "specs": {name: asdict(spec) for name, spec in specs.items()},
        "sensitivity_tensors_used": sensitivity_hits,
        "tensors": tensors,
    }
