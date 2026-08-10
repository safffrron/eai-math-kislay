"""Cross-layer MLP sharing with low-rank, layer-specific weight deltas.

Hard tying erased every layer's identity and scored zero in Round 8.  This
module keeps one full MLP per contiguous Middle-Cycle group and approximates
each follower as ``shared_base + U @ V.T``.  It is the directly testable
initialization used by DeltaLLM-style recovery and the same broad idea as Basis
Sharing: shared storage plus small layer-specific coefficients.

The evaluation checkpoint expands the deltas back to ordinary dense weights so
vLLM needs no custom kernel.  The report separately counts the compressed
representation; a submission decompressor would perform the same expansion.
"""

from __future__ import annotations

from typing import Any

import torch

from .sharing import MLP_PROJECTIONS, find_decoder_layers, sharing_groups


def low_rank_delta(
    anchor: torch.Tensor,
    target: torch.Tensor,
    rank: int,
    *,
    device: str,
    niter: int = 1,
    seed: int = 0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return ``anchor + rank-r(target-anchor)`` and reconstruction metrics."""
    if rank < 1 or rank > min(target.shape):
        raise ValueError(f"rank {rank} is invalid for matrix {tuple(target.shape)}")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    base = anchor.detach().to(device=device, dtype=torch.float32)
    wanted = target.detach().to(device=device, dtype=torch.float32)
    delta = wanted - base
    delta_norm = torch.linalg.vector_norm(delta)
    target_norm = torch.linalg.vector_norm(wanted)

    # Oversampling materially improves randomized SVD at almost no storage cost;
    # only the requested rank is retained in the representation.
    q = min(rank + 8, min(delta.shape))
    u, s, v = torch.svd_lowrank(delta, q=q, niter=niter)
    approximation = (u[:, :rank] * s[:rank]) @ v[:, :rank].T
    residual = delta - approximation
    residual_norm = torch.linalg.vector_norm(residual)
    restored = (base + approximation).to(dtype=target.dtype, device="cpu")

    metrics = {
        "relative_delta_error": float(residual_norm / delta_norm.clamp_min(1e-12)),
        "relative_weight_error": float(residual_norm / target_norm.clamp_min(1e-12)),
        "delta_norm": float(delta_norm),
        "residual_norm": float(residual_norm),
    }
    del base, wanted, delta, approximation, residual, u, s, v
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return restored, metrics


def apply_delta_sharing(
    model: torch.nn.Module,
    factor: int,
    rank: int,
    *,
    device: str,
    niter: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Approximate follower MLPs in place and count the compressed form."""
    layers = find_decoder_layers(model)
    groups = sharing_groups(len(layers), factor)
    dense_mlp_params = sum(
        getattr(layer.mlp, projection).weight.numel()
        for layer in layers
        for projection in MLP_PROJECTIONS
    )
    basis_layers: set[int] = {0, 1, len(layers) - 1}
    follower_layers: set[int] = set()
    rows: list[dict[str, Any]] = []
    delta_params = 0

    with torch.no_grad():
        for group_index, group in enumerate(groups):
            if len(group) < 2:
                basis_layers.update(group)
                continue
            anchor_index = group[0]
            basis_layers.add(anchor_index)
            for follower_index in group[1:]:
                follower_layers.add(follower_index)
                for projection_index, projection in enumerate(MLP_PROJECTIONS):
                    anchor = getattr(layers[anchor_index].mlp, projection).weight
                    follower = getattr(layers[follower_index].mlp, projection).weight
                    restored, metrics = low_rank_delta(
                        anchor,
                        follower,
                        rank,
                        device=device,
                        niter=niter,
                        seed=seed + group_index * 10_000 + follower_index * 10 + projection_index,
                    )
                    follower.copy_(restored)
                    delta_params += rank * (follower.shape[0] + follower.shape[1])
                    rows.append(
                        {
                            "group": group_index,
                            "anchor_layer": anchor_index,
                            "follower_layer": follower_index,
                            "projection": projection,
                            "shape": list(follower.shape),
                            **metrics,
                        }
                    )

    basis_params = sum(
        getattr(layers[index].mlp, projection).weight.numel()
        for index in sorted(basis_layers)
        for projection in MLP_PROJECTIONS
    )
    represented = basis_params + delta_params
    return {
        "factor": factor,
        "rank": rank,
        "niter": niter,
        "groups": [group for group in groups if len(group) > 1],
        "basis_layers": sorted(basis_layers),
        "follower_layers": sorted(follower_layers),
        "dense_mlp_params": dense_mlp_params,
        "basis_params": basis_params,
        "delta_params": delta_params,
        "represented_mlp_params": represented,
        "mlp_parameter_fraction": represented / dense_mlp_params,
        "bf16_representation_bytes": represented * 2,
        "max_relative_weight_error": max(row["relative_weight_error"] for row in rows),
        "mean_relative_weight_error": sum(row["relative_weight_error"] for row in rows) / len(rows),
        "max_relative_delta_error": max(row["relative_delta_error"] for row in rows),
        "rows": rows,
    }
