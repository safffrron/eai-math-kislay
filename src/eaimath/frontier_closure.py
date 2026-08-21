"""Bounded mathematical ports used by the Round-24 frontier-closure screen.

These functions are deliberately architecture-neutral tensor primitives.  They
do not claim bit-for-bit equivalence with the upstream TWLA, NanoQuant, KronQ,
QuIP#, or ExTernD repositories.  Round 24 uses them to test each changed
mathematical premise on identical Qwen3.5 activations before deciding whether a
full architecture port is warranted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class ClosureMetrics:
    relative_weight_error: float
    activation_mse: float
    output_cosine: float
    output_jsd: float
    recurrence_drift: float
    representation_bytes: int


def _groups(weight: torch.Tensor, group_size: int) -> tuple[torch.Tensor, tuple[int, ...]]:
    shape = tuple(weight.shape)
    width = shape[-1]
    group = group_size if group_size > 0 and width % group_size == 0 else width
    return weight.detach().float().reshape(-1, group), shape


def _coordinate_weights(
    groups: torch.Tensor,
    shape: tuple[int, ...],
    importance: torch.Tensor | None,
) -> torch.Tensor:
    if importance is None or len(shape) != 2 or importance.numel() != shape[-1]:
        return torch.ones_like(groups)
    weights = importance.detach().float().clamp_min(0)
    weights = weights / weights.mean().clamp_min(1e-12)
    return weights.reshape(1, -1).expand(shape[0], -1).reshape_as(groups)


def symmetric_ternary(
    weight: torch.Tensor,
    *,
    importance: torch.Tensor | None = None,
    group_size: int = 256,
) -> torch.Tensor:
    groups, shape = _groups(weight, group_size)
    coordinate = _coordinate_weights(groups, shape, importance)
    magnitude = groups.abs()
    mean = (magnitude * coordinate).sum(1, keepdim=True) / coordinate.sum(
        1, keepdim=True
    ).clamp_min(1e-12)
    best = torch.zeros_like(groups)
    best_error = torch.full((groups.shape[0], 1), float("inf"), device=groups.device)
    for multiplier in (0.25, 0.35, 0.45, 0.55, 0.65, 0.8, 1.0):
        mask = magnitude >= multiplier * mean
        selected = coordinate * mask
        scale = (magnitude * selected).sum(1, keepdim=True) / selected.sum(
            1, keepdim=True
        ).clamp_min(1e-12)
        candidate = groups.sign() * mask * scale
        error = ((groups - candidate).square() * coordinate).sum(1, keepdim=True)
        improve = error < best_error
        best = torch.where(improve, candidate, best)
        best_error = torch.where(improve, error, best_error)
    return best.reshape(shape).to(weight.dtype)


def e2m_asymmetric_ternary(
    weight: torch.Tensor,
    *,
    importance: torch.Tensor | None = None,
    group_size: int = 256,
    iterations: int = 3,
) -> torch.Tensor:
    """E2M-inspired asymmetric {-a, 0, +b} relocation.

    Unlike the earlier symmetric ternary control, positive and negative
    manifolds receive independent weighted least-squares scales and are
    alternated with a threshold search.
    """

    groups, shape = _groups(weight, group_size)
    coordinate = _coordinate_weights(groups, shape, importance)
    magnitude = groups.abs()
    center = (magnitude * coordinate).sum(1, keepdim=True) / coordinate.sum(
        1, keepdim=True
    ).clamp_min(1e-12)
    best = torch.zeros_like(groups)
    best_error = torch.full((groups.shape[0], 1), float("inf"), device=groups.device)
    multipliers = torch.linspace(0.18, 1.15, 12, device=groups.device)
    for _ in range(max(1, iterations)):
        for multiplier in multipliers:
            mask = magnitude >= multiplier * center
            positive = mask & (groups >= 0)
            negative = mask & (groups < 0)
            pos_weight = coordinate * positive
            neg_weight = coordinate * negative
            pos_scale = (groups.clamp_min(0) * pos_weight).sum(1, keepdim=True) / pos_weight.sum(
                1, keepdim=True
            ).clamp_min(1e-12)
            neg_scale = ((-groups).clamp_min(0) * neg_weight).sum(1, keepdim=True) / neg_weight.sum(
                1, keepdim=True
            ).clamp_min(1e-12)
            candidate = torch.where(
                positive,
                pos_scale,
                torch.where(negative, -neg_scale, torch.zeros_like(groups)),
            )
            error = ((groups - candidate).square() * coordinate).sum(1, keepdim=True)
            improve = error < best_error
            best = torch.where(improve, candidate, best)
            best_error = torch.where(improve, error, best_error)
        center = best.abs().sum(1, keepdim=True) / best.ne(0).sum(1, keepdim=True).clamp_min(1)
    return best.reshape(shape).to(weight.dtype)


def binary_admm(
    weight: torch.Tensor,
    *,
    importance: torch.Tensor | None = None,
    group_size: int = 256,
    iterations: int = 12,
    rho: float = 0.25,
) -> torch.Tensor:
    """Bounded latent-binary ADMM screen with best-iterate retention."""

    groups, shape = _groups(weight, group_size)
    coordinate = _coordinate_weights(groups, shape, importance)
    dual = torch.zeros_like(groups)
    latent = groups.clone()
    best = torch.zeros_like(groups)
    best_error = torch.full((groups.shape[0], 1), float("inf"), device=groups.device)
    for _ in range(max(1, iterations)):
        signs = torch.where(latent + dual >= 0, 1.0, -1.0)
        scale = ((groups + dual) * signs * coordinate).sum(1, keepdim=True) / coordinate.sum(
            1, keepdim=True
        ).clamp_min(1e-12)
        scale = scale.abs().clamp_min(1e-8)
        quantized = signs * scale
        error = ((groups - quantized).square() * coordinate).sum(1, keepdim=True)
        improve = error < best_error
        best = torch.where(improve, quantized, best)
        best_error = torch.where(improve, error, best_error)
        latent = (groups + rho * (quantized - dual)) / (1.0 + rho)
        dual = dual + latent - quantized
    return best.reshape(shape).to(weight.dtype)


def uniform_quantize(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int = 128,
) -> torch.Tensor:
    groups, shape = _groups(weight, group_size)
    qmax = 2 ** (bits - 1) - 1
    scale = (groups.abs().amax(1, keepdim=True) / qmax).clamp_min(1e-8)
    values = (groups / scale).round().clamp(-qmax - 1, qmax) * scale
    return values.reshape(shape).to(weight.dtype)


def kronq_diagonal(
    weight: torch.Tensor,
    *,
    input_importance: torch.Tensor | None,
    output_importance: torch.Tensor | None,
    bits: int,
    group_size: int = 128,
) -> torch.Tensor:
    """Two-sided diagonal K-FAC control used before a full KronQ port.

    The transform is computed in bounded row/column blocks.  It retains both
    activation and output-gradient curvature, unlike the Round-17 allocator,
    while avoiding an unbounded 9216x9216 covariance materialization.
    """

    if weight.ndim != 2:
        return uniform_quantize(weight, bits=bits, group_size=group_size)
    rows, columns = weight.shape
    left = (
        torch.ones(rows, device=weight.device)
        if output_importance is None or output_importance.numel() != rows
        else output_importance.to(weight.device).float().clamp_min(1e-12).sqrt()
    )
    right = (
        torch.ones(columns, device=weight.device)
        if input_importance is None or input_importance.numel() != columns
        else input_importance.to(weight.device).float().clamp_min(1e-12).sqrt()
    )
    left = (left / left.median().clamp_min(1e-6)).clamp(0.125, 8.0)
    right = (right / right.median().clamp_min(1e-6)).clamp(0.125, 8.0)
    shaped = weight.float() * left[:, None] * right[None, :]
    coded = uniform_quantize(shaped, bits=bits, group_size=group_size).float()
    return (coded / left[:, None] / right[None, :]).to(weight.dtype)


def parity_lattice_quantize(
    weight: torch.Tensor,
    *,
    vector_dim: int = 8,
    group_size: int = 128,
) -> torch.Tensor:
    """Two-bit parity-lattice vector control inspired by E8P/QTIP.

    Four signed coordinate levels are followed by an even-parity correction in
    each eight-dimensional vector.  This is intentionally called a parity
    lattice control, not a reproduction of QuIP#'s E8P codebook.
    """

    if group_size % vector_dim:
        raise ValueError("group_size must be divisible by vector_dim")
    flat = weight.detach().float().reshape(-1)
    padding = (-flat.numel()) % group_size
    if padding:
        flat = torch.nn.functional.pad(flat, (0, padding))
    groups = flat.reshape(-1, group_size)
    # One scale per 128-weight group, not per 8-vector. Together with one
    # parity bit per vector this is 2.25 bpw including BF16 scales.
    scale = (groups.square().mean(1, keepdim=True).sqrt() / 2.0).clamp_min(1e-8)
    normalized = (groups / scale).reshape(-1, vector_dim)
    levels = torch.tensor([-3.0, -1.0, 1.0, 3.0], device=weight.device)
    distances = (normalized[..., None] - levels).square()
    indices = distances.argmin(-1)
    odd = indices.sum(1).remainder(2).bool()
    if odd.any():
        current = distances.gather(-1, indices[..., None]).squeeze(-1)
        alternatives = distances.clone()
        alternatives.scatter_(-1, indices[..., None], float("inf"))
        alt_cost, alt_index = alternatives.min(-1)
        penalty = alt_cost - current
        coordinate = penalty.argmin(1)
        rows = torch.arange(indices.shape[0], device=indices.device)[odd]
        cols = coordinate[odd]
        indices[rows, cols] = alt_index[rows, cols]
    restored = (levels[indices].reshape(-1, group_size) * scale).reshape(-1, vector_dim)
    return restored.reshape(-1)[: weight.numel()].reshape_as(weight).to(weight.dtype)


def expanded_rank_ternary(
    weight: torch.Tensor,
    *,
    rank_ratio: float = 1.25,
    max_rank: int = 384,
) -> tuple[torch.Tensor, int]:
    """ExTernD-style B diag(D) C factor screen on a bounded matrix."""

    if weight.ndim != 2:
        raise ValueError("expanded-rank ternary requires a matrix")
    target = weight.detach().float()
    rank = min(max_rank, max(1, int(rank_ratio * min(target.shape))))
    q = min(rank, min(target.shape))
    if min(target.shape) > max_rank:
        u, singular, v = torch.svd_lowrank(target, q=q, niter=2)
        vh = v.T
    else:
        u, singular, vh = torch.linalg.svd(target, full_matrices=False)
    u = u[:, :q]
    vh = vh[:q]
    left = torch.where(u.abs() >= 0.5 * u.abs().mean(0, keepdim=True), u.sign(), 0.0)
    right = torch.where(vh.abs() >= 0.5 * vh.abs().mean(1, keepdim=True), vh.sign(), 0.0)
    projected = target @ right.T
    denominator = (left.square().sum(0) * right.square().sum(1)).clamp_min(1e-12)
    scales = (left * projected).sum(0) / denominator
    restored = (left * scales) @ right
    # Five trits per byte for both factors plus BF16 diagonal scales.
    factor_trits = left.numel() + right.numel()
    physical_bytes = math.ceil(factor_trits / 5) + scales.numel() * 2
    return restored.to(weight.dtype), physical_bytes


def recurrence_aware_ternary(
    weight: torch.Tensor,
    inputs: torch.Tensor,
    *,
    steps: int = 24,
    learning_rate: float = 2e-3,
) -> torch.Tensor:
    """Optimize realized ternary values against a recurrent trajectory proxy."""

    target = weight.detach().float()
    sample = inputs.detach().float()
    latent = target.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([latent], lr=learning_rate)
    teacher = sample @ target.T
    for _ in range(max(1, steps)):
        hard = e2m_asymmetric_ternary(
            latent,
            group_size=min(256, latent.shape[-1]),
            iterations=1,
        ).float()
        straight_through = latent + (hard - latent).detach()
        student = sample @ straight_through.T
        hidden_teacher = torch.zeros_like(teacher[:1])
        hidden_student = torch.zeros_like(student[:1])
        loss = student.new_zeros(())
        for start in range(0, sample.shape[0], 64):
            stop = min(sample.shape[0], start + 64)
            hidden_teacher = 0.9 * hidden_teacher + teacher[start:stop].mean(0, keepdim=True)
            hidden_student = 0.9 * hidden_student + student[start:stop].mean(0, keepdim=True)
            loss = loss + (hidden_student - hidden_teacher).square().mean()
        loss = loss + 0.25 * (student - teacher).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return e2m_asymmetric_ternary(latent.detach(), group_size=min(256, latent.shape[-1])).to(
        weight.dtype
    )


def greedy_row_alignment(reference: torch.Tensor, follower: torch.Tensor) -> torch.Tensor:
    """Return a deterministic bijection maximizing approximate row cosine."""

    if reference.shape != follower.shape or reference.ndim != 2:
        raise ValueError("row alignment requires same-shaped matrices")
    if reference.shape[0] > 1024:
        # A full O(rows^2) assignment is not viable for 9,216-row MLP maps.
        # Sorting a deterministic two-moment signature is a bijective,
        # physically free alignment rule reconstructed from the anchor.
        reference_signature = reference.float().mean(1) + 0.125 * reference.float().std(1)
        follower_signature = follower.float().mean(1) + 0.125 * follower.float().std(1)
        reference_order = reference_signature.argsort()
        follower_order = follower_signature.argsort()
        permutation = torch.empty_like(follower_order)
        permutation[follower_order] = reference_order
        return permutation
    left = torch.nn.functional.normalize(reference.float(), dim=1)
    right = torch.nn.functional.normalize(follower.float(), dim=1)
    similarity = right @ left.T
    order = similarity.reshape(-1).argsort(descending=True)
    rows = similarity.shape[0]
    assigned_follower = torch.zeros(rows, dtype=torch.bool, device=similarity.device)
    assigned_reference = torch.zeros(rows, dtype=torch.bool, device=similarity.device)
    permutation = torch.full((rows,), -1, dtype=torch.long, device=similarity.device)
    for flat_index in order.tolist():
        follower_row, reference_row = divmod(flat_index, rows)
        if assigned_follower[follower_row] or assigned_reference[reference_row]:
            continue
        permutation[follower_row] = reference_row
        assigned_follower[follower_row] = True
        assigned_reference[reference_row] = True
        if bool(assigned_follower.all()):
            break
    return permutation


def predictive_residual(
    reference: torch.Tensor,
    follower: torch.Tensor,
    *,
    residual_bits: int = 2,
) -> tuple[torch.Tensor, int]:
    permutation = greedy_row_alignment(reference, follower)
    prediction = reference.index_select(0, permutation)
    residual = follower - prediction
    coded = uniform_quantize(residual, bits=residual_bits, group_size=128)
    restored = prediction + coded
    index_bytes = permutation.numel() * (2 if permutation.numel() <= 65535 else 4)
    groups = math.ceil(residual.numel() / 128)
    physical_bytes = math.ceil(residual.numel() * residual_bits / 8) + groups * 2 + index_bytes
    return restored.to(follower.dtype), physical_bytes


def representation_bytes(kind: str, weight: torch.Tensor, group_size: int = 128) -> int:
    groups = math.ceil(weight.numel() / group_size)
    if kind == "binary":
        return math.ceil(weight.numel() / 8) + groups * 2
    if kind == "ternary":
        return groups * math.ceil(group_size / 5) + groups * 4
    if kind == "int2":
        return math.ceil(weight.numel() * 2 / 8) + groups * 2
    if kind == "int3":
        return math.ceil(weight.numel() * 3 / 8) + groups * 2
    if kind == "int6":
        return math.ceil(weight.numel() * 6 / 8) + groups * 2
    if kind == "parity2":
        vectors = math.ceil(weight.numel() / 8)
        return math.ceil(weight.numel() * 2 / 8) + math.ceil(vectors / 8) + groups * 2
    raise ValueError(kind)


def measure_candidate(
    original: torch.Tensor,
    candidate: torch.Tensor,
    inputs: torch.Tensor,
    *,
    physical_bytes: int,
) -> ClosureMetrics:
    original_f = original.detach().float()
    candidate_f = candidate.detach().float()
    sample = inputs.detach().float()
    teacher = sample @ original_f.T
    student = sample @ candidate_f.T
    delta = original_f - candidate_f
    relative = float(delta.norm() / original_f.norm().clamp_min(1e-12))
    activation_mse = float((teacher - student).square().mean())
    output_cosine = float(torch.nn.functional.cosine_similarity(teacher, student, dim=-1).mean())
    width = min(teacher.shape[-1], 512)
    teacher_prob = torch.softmax(teacher[:, :width].clamp(-30, 30), dim=-1)
    student_prob = torch.softmax(student[:, :width].clamp(-30, 30), dim=-1)
    mixture = 0.5 * (teacher_prob + student_prob)
    jsd = 0.5 * (
        torch.nn.functional.kl_div(mixture.log(), teacher_prob, reduction="batchmean")
        + torch.nn.functional.kl_div(mixture.log(), student_prob, reduction="batchmean")
    )
    teacher_state = torch.zeros(teacher.shape[-1], device=teacher.device)
    student_state = torch.zeros_like(teacher_state)
    for start in range(0, teacher.shape[0], 64):
        teacher_state = 0.9 * teacher_state + teacher[start : start + 64].mean(0)
        student_state = 0.9 * student_state + student[start : start + 64].mean(0)
    recurrence = float(
        (teacher_state - student_state).norm() / teacher_state.norm().clamp_min(1e-12)
    )
    return ClosureMetrics(
        relative_weight_error=relative,
        activation_mse=activation_mse,
        output_cosine=output_cosine,
        output_jsd=float(jsd),
        recurrence_drift=recurrence,
        representation_bytes=int(physical_bytes),
    )


def evaluate_pair(
    original: torch.Tensor,
    inputs: torch.Tensor,
    baseline_builder: Callable[[torch.Tensor], torch.Tensor],
    candidate_builder: Callable[[torch.Tensor], torch.Tensor],
    *,
    baseline_bytes: int,
    candidate_bytes: int,
) -> tuple[ClosureMetrics, ClosureMetrics, float]:
    baseline = baseline_builder(original)
    candidate = candidate_builder(original)
    baseline_metrics = measure_candidate(original, baseline, inputs, physical_bytes=baseline_bytes)
    candidate_metrics = measure_candidate(
        original, candidate, inputs, physical_bytes=candidate_bytes
    )
    improvement = (baseline_metrics.activation_mse - candidate_metrics.activation_mse) / max(
        baseline_metrics.activation_mse, 1e-12
    )
    return baseline_metrics, candidate_metrics, float(improvement)
