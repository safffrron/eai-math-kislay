"""Bounded, falsifiable screens for the remaining experiment-tree leaves.

These are project-native mathematical premise tests, not claims of reproducing
every cited upstream system.  Each function operates on a small real Qwen3.5
matrix/activation slice and returns the measurements needed by the tree's
predeclared kill gate.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .frontier_closure import uniform_quantize


def output_metrics(weight: torch.Tensor, candidate: torch.Tensor, inputs: torch.Tensor) -> dict:
    teacher = inputs.float() @ weight.float().T
    student = inputs.float() @ candidate.float().T
    mse = float((student - teacher).square().mean())
    denominator = float(teacher.square().mean())
    cosine = float(F.cosine_similarity(teacher.flatten(), student.flatten(), dim=0))
    return {
        "activation_mse": mse,
        "activation_nmse": mse / max(denominator, 1e-12),
        "output_cosine": cosine,
        "relative_weight_error": float(
            (candidate.float() - weight.float()).norm() / weight.float().norm().clamp_min(1e-12)
        ),
    }


def compare(
    weight: torch.Tensor,
    inputs: torch.Tensor,
    baseline: torch.Tensor,
    candidate: torch.Tensor,
) -> dict:
    old = output_metrics(weight, baseline, inputs)
    new = output_metrics(weight, candidate, inputs)
    return {
        "baseline": old,
        "candidate": new,
        "activation_mse_improvement": (
            old["activation_mse"] - new["activation_mse"]
        ) / max(old["activation_mse"], 1e-12),
    }


def log_scale_dpcm(weight: torch.Tensor, *, bits: int = 3, group: int = 128) -> tuple[torch.Tensor, dict]:
    rows = weight.float().reshape(-1, group)
    qmax = 2 ** (bits - 1) - 1
    scale = (rows.abs().amax(1) / qmax).clamp_min(1e-8)
    codes = (rows / scale[:, None]).round().clamp(-qmax - 1, qmax)
    reconstructed_scales = []
    for start in range(0, scale.numel(), 32):
        block = scale[start : start + 32]
        logs = block.log2()
        low, high = logs.min(), logs.max()
        step = ((high - low) / 63).clamp_min(1e-8)
        reconstructed_scales.append(low.add(((logs - low) / step).round() * step).exp2())
    decoded = torch.cat(reconstructed_scales)
    restored = (codes * decoded[:, None]).reshape_as(weight)
    ordinary_bytes = math.ceil(weight.numel() * bits / 8) + scale.numel() * 2
    dpcm_bytes = math.ceil(weight.numel() * bits / 8) + math.ceil(scale.numel() / 32) * 4 + math.ceil(scale.numel() * 6 / 8)
    return restored.to(weight.dtype), {
        "ordinary_bytes": ordinary_bytes,
        "candidate_bytes": dpcm_bytes,
        "scale_savings_fraction": (ordinary_bytes - dpcm_bytes) / ordinary_bytes,
        "max_relative_scale_error": float(((decoded - scale).abs() / scale).max()),
    }


def klt_quantize(weight: torch.Tensor, inputs: torch.Tensor, *, bits: int = 2) -> torch.Tensor:
    centered = inputs.float() - inputs.float().mean(0, keepdim=True)
    covariance = centered.T @ centered / max(centered.shape[0] - 1, 1)
    _values, rotation = torch.linalg.eigh(covariance)
    rotated_weight = weight.float() @ rotation
    coded = uniform_quantize(rotated_weight, bits=bits, group_size=rotated_weight.shape[-1])
    return (coded.float() @ rotation.T).to(weight.dtype)


def learned_pair_rotation(
    weight: torch.Tensor,
    inputs: torch.Tensor,
    *,
    bits: int = 2,
    sweeps: int = 2,
) -> tuple[torch.Tensor, int]:
    """Greedy Givens butterfly learned directly against activation MSE."""
    width = weight.shape[1]
    rotation = torch.eye(width, device=weight.device)
    angles = 0
    for _ in range(sweeps):
        stride = 1
        while stride < width:
            for left in range(0, width - stride, 2 * stride):
                for offset in range(min(stride, width - left - stride)):
                    i, j = left + offset, left + stride + offset
                    best_angle, best_loss = 0.0, float("inf")
                    for angle in (-0.35, -0.175, 0.0, 0.175, 0.35):
                        trial = rotation.clone()
                        c, s = math.cos(angle), math.sin(angle)
                        first, second = trial[:, i].clone(), trial[:, j].clone()
                        trial[:, i] = c * first + s * second
                        trial[:, j] = -s * first + c * second
                        transformed = weight.float() @ trial
                        coded = uniform_quantize(
                            transformed, bits=bits, group_size=transformed.shape[-1]
                        )
                        candidate = coded.float() @ trial.T
                        loss = output_metrics(weight, candidate, inputs)["activation_mse"]
                        if loss < best_loss:
                            best_angle, best_loss = angle, loss
                    if best_angle:
                        c, s = math.cos(best_angle), math.sin(best_angle)
                        first, second = rotation[:, i].clone(), rotation[:, j].clone()
                        rotation[:, i] = c * first + s * second
                        rotation[:, j] = -s * first + c * second
                        angles += 1
            stride *= 2
    transformed = weight.float() @ rotation
    coded = uniform_quantize(transformed, bits=bits, group_size=transformed.shape[-1])
    return (coded.float() @ rotation.T).to(weight.dtype), angles * 2


def balanced_head_prune(
    weight: torch.Tensor, inputs: torch.Tensor, *, heads: int = 8, drop: int = 1
) -> tuple[torch.Tensor, dict]:
    if weight.shape[0] % heads:
        heads = math.gcd(weight.shape[0], heads)
    block = weight.shape[0] // heads
    outputs = inputs.float() @ weight.float().T
    energies = outputs.reshape(outputs.shape[0], heads, block).square().mean((0, 2))
    removed = energies.argsort()[:drop]
    candidate = weight.clone()
    for head in removed.tolist():
        candidate[head * block : (head + 1) * block] = 0
    return candidate, {
        "discarded_energy_fraction": float(energies[removed].sum() / energies.sum()),
        "removed_heads": removed.tolist(),
        "parameter_savings_fraction": drop / heads,
    }


def sparse_binary_residual(
    weight: torch.Tensor, *, fraction: float = 1 / 32
) -> tuple[torch.Tensor, dict]:
    scale = weight.float().abs().mean(1, keepdim=True).clamp_min(1e-8)
    base = weight.float().sign() * scale
    residual = weight.float() - base
    count = max(1, int(residual.numel() * fraction))
    flat = residual.flatten()
    indices = flat.abs().topk(count).indices
    values = flat.index_select(0, indices)
    level = values.abs().amax().clamp_min(1e-8) / 127
    quantized = (values / level).round().clamp(-128, 127) * level
    candidate = base.flatten()
    candidate.index_add_(0, indices, quantized)
    # One base bit, one BF16 row scale, gap-coded positions conservatively
    # charged at ceil(log2(N/k)) bits, int8 values and one BF16 residual scale.
    position_bits = math.ceil(math.log2(max(residual.numel() / count, 2)))
    physical = math.ceil(weight.numel() / 8) + weight.shape[0] * 2
    physical += math.ceil(count * position_bits / 8) + count + 2
    return candidate.reshape_as(weight).to(weight.dtype), {
        "exceptions": count,
        "position_bits": position_bits,
        "physical_bytes": physical,
    }


def _kmeans(points: torch.Tensor, size: int, iterations: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    if points.shape[0] < size:
        size = points.shape[0]
    centers = points[torch.linspace(0, points.shape[0] - 1, size).long()].clone()
    for _ in range(iterations):
        distance = torch.cdist(points.float(), centers.float())
        assignment = distance.argmin(1)
        sums = torch.zeros_like(centers)
        sums.index_add_(0, assignment, points)
        counts = torch.bincount(assignment, minlength=size).clamp_min(1).to(points.dtype)
        centers = sums / counts[:, None]
    assignment = torch.cdist(points.float(), centers.float()).argmin(1)
    return centers, assignment


def product_quantize(
    weight: torch.Tensor, *, rotate: bool, vector: int = 32, subvector: int = 8
) -> tuple[torch.Tensor, dict]:
    flat = weight.float().flatten()
    flat = F.pad(flat, (0, (-flat.numel()) % vector))
    points = flat.reshape(-1, vector)
    rotation = torch.eye(vector, device=weight.device)
    if rotate:
        centered = points - points.mean(0, keepdim=True)
        _values, rotation = torch.linalg.eigh(centered.T @ centered)
        points = points @ rotation
    restored_parts = []
    codebook_values = 0
    for start in range(0, vector, subvector):
        centers, assignment = _kmeans(points[:, start : start + subvector], 16)
        restored_parts.append(centers.index_select(0, assignment))
        codebook_values += centers.numel()
    restored = torch.cat(restored_parts, 1)
    if rotate:
        restored = restored @ rotation.T
    restored = restored.flatten()[: weight.numel()].reshape_as(weight)
    vectors = points.shape[0]
    bytes_used = math.ceil(vectors * (vector // subvector) * 4 / 8) + codebook_values * 2
    if rotate:
        bytes_used += vector * vector * 2
    return restored.to(weight.dtype), {"physical_bytes": bytes_used, "codebook_values": codebook_values}


def tt_svd(tensor: torch.Tensor, shape: tuple[int, ...], rank: int) -> tuple[torch.Tensor, int]:
    value = tensor.float().reshape(shape)
    cores = []
    left_rank = 1
    unfolding = value
    for mode in shape[:-1]:
        matrix = unfolding.reshape(left_rank * mode, -1)
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        use = min(rank, s.numel())
        cores.append(u[:, :use].reshape(left_rank, mode, use))
        unfolding = s[:use, None] * vh[:use]
        left_rank = use
    cores.append(unfolding.reshape(left_rank, shape[-1], 1))
    reconstructed = cores[0]
    for core in cores[1:]:
        reconstructed = torch.einsum("...ir,rjo->...ijo", reconstructed, core)
    values = sum(core.numel() for core in cores)
    return reconstructed.reshape_as(tensor).to(tensor.dtype), values * 2


def haar_energy(depth_weights: torch.Tensor, coarse_planes: int = 8) -> dict:
    values = depth_weights.float().clone()
    planes = values.shape[0]
    width = planes
    while width > 1:
        even = values[:width:2].clone()
        odd = values[1:width:2].clone()
        half = width // 2
        values[:half] = (even + odd) / math.sqrt(2)
        values[half:width] = (even - odd) / math.sqrt(2)
        width = half
    energy = values.square().flatten(1).sum(1)
    order = energy.argsort(descending=True)
    retained = float(energy[order[:coarse_planes]].sum() / energy.sum())
    return {"coarse_energy_fraction": retained, "planes": planes, "coarse_planes": coarse_planes}


def low_rank(weight: torch.Tensor, rank: int) -> tuple[torch.Tensor, int]:
    u, s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
    use = min(rank, s.numel())
    return ((u[:, :use] * s[:use]) @ vh[:use]).to(weight.dtype), use * (weight.shape[0] + weight.shape[1]) * 2


def littlebit_itq(weight: torch.Tensor, rank: int = 32, iterations: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    u, s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
    use = min(rank, s.numel())
    left = u[:, :use] * s[:use].sqrt()
    right = vh[:use].T * s[:use].sqrt()
    joined = torch.cat([left, right], 0)
    baseline_l = left.sign() * left.abs().mean(0, keepdim=True)
    baseline_r = right.sign() * right.abs().mean(0, keepdim=True)
    baseline = baseline_l @ baseline_r.T
    rotation = torch.eye(use, device=weight.device)
    for _ in range(iterations):
        binary = (joined @ rotation).sign()
        p, _s, qh = torch.linalg.svd(joined.T @ binary, full_matrices=False)
        rotation = p @ qh
    aligned = joined @ rotation
    scale = aligned.abs().mean(0, keepdim=True)
    binary = aligned.sign() * scale
    candidate = binary[: left.shape[0]] @ binary[left.shape[0] :].T
    return baseline.to(weight.dtype), candidate.to(weight.dtype)


def train_two_bit(
    weight: torch.Tensor, inputs: torch.Tensor, *, steps: int = 48, lr: float = 2e-2
) -> torch.Tensor:
    target = weight.float()
    latent = target.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([latent], lr=lr)
    teacher = inputs.float() @ target.T
    for _ in range(steps):
        hard = uniform_quantize(latent, bits=2, group_size=latent.shape[-1]).float()
        straight = latent + (hard - latent).detach()
        student = inputs.float() @ straight.T
        loss = (student - teacher).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return uniform_quantize(latent.detach(), bits=2, group_size=latent.shape[-1])


def train_autoencoder(points: torch.Tensor, latent: int = 32, steps: int = 80) -> tuple[torch.Tensor, int]:
    encoder = torch.nn.Linear(points.shape[1], latent, bias=False, device=points.device)
    decoder = torch.nn.Linear(latent, points.shape[1], bias=False, device=points.device)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-2)
    for _ in range(steps):
        code = encoder(points.float())
        scale = code.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
        hard = (code / scale).round().clamp(-128, 127) * scale
        straight = code + (hard - code).detach()
        output = decoder(straight)
        loss = (output - points.float()).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        code = encoder(points.float())
        scale = code.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
        hard = (code / scale).round().clamp(-128, 127) * scale
        output = decoder(hard)
    physical = points.shape[0] * latent + points.shape[0] * 2
    physical += (points.shape[1] * latent * 2) * 2
    return output.to(points.dtype), physical


def tile_dictionary(weights: list[torch.Tensor], size: int = 256) -> tuple[list[torch.Tensor], dict]:
    shapes = [tuple(weight.shape) for weight in weights]
    tiles_per = []
    for weight in weights:
        rows = weight.shape[0] // 8 * 8
        cols = weight.shape[1] // 8 * 8
        tiles = weight[:rows, :cols].reshape(rows // 8, 8, cols // 8, 8)
        tiles_per.append(tiles.permute(0, 2, 1, 3).reshape(-1, 64))
    points = torch.cat(tiles_per)
    centers, assignment = _kmeans(points, size, iterations=8)
    outputs = []
    offset = 0
    for weight, shape, tiles in zip(weights, shapes, tiles_per):
        count = tiles.shape[0]
        decoded = centers.index_select(0, assignment[offset : offset + count])
        offset += count
        rows, cols = shape[0] // 8 * 8, shape[1] // 8 * 8
        decoded = decoded.reshape(rows // 8, cols // 8, 8, 8).permute(0, 2, 1, 3)
        restored = weight.clone()
        restored[:rows, :cols] = decoded.reshape(rows, cols)
        outputs.append(restored)
    physical = points.shape[0] + centers.numel() * 2
    return outputs, {"physical_bytes": physical, "tiles": points.shape[0], "atoms": centers.shape[0]}
