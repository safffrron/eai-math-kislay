"""MLP layer sharing — buying size structurally instead of with bits.

Bucket A (<=0.84 GB) is out of reach by quantization alone. ParetoQ measures 3-
and 4-bit QAT saturating at 10 B tokens while sub-2-bit needs 30 B, because
sub-2-bit "breaks the grid" and has to form new representations rather than nudge
within one. Our token budget is 1-3 B. So the bits have to stay at 3-4 and the
size has to come from somewhere else.

The MLPs are 53.9% of the model (2.26 B of 4.21 B). Tying one MLP block across
every k-th layer divides that by k while keeping every forward pass intact --
unlike depth pruning, which deletes the pass as well and collapses this workload
(GSM8K 79.3 -> 0.9 at 25% removal; AIME24 gone after a single layer).

**Why this is measurable tonight with no new inference code.** We tie the
*Parameters*, so `apply_recipe`'s existing data_ptr dedup counts the block once
and the size report is the real shared size. Then `untie` clones them back into
separate storage before saving, so what lands on disk is an ordinary checkpoint
that vLLM loads unchanged. Accuracy measured on that checkpoint is exactly the
shared model's accuracy -- the tying is mathematically identical, only the
storage differs. A submission would ship the deduped form plus an expansion
step, which is precisely the "compression + decompression" pair the course asks
for.

**What this does NOT do.** There is no recovery training here. Averaging k
learned blocks into one and running it cold measures the *raw damage*, which is
the number we need to size the LoRA/distillation budget against -- not a result
to submit. Expect it to look bad.

Middle-Cycle only: layers 0, 1 and the last are left alone. They are
independently found to be functionally distinct in Qwen3-4B, and tying them is a
known way to destroy a model for no size win worth having.
"""

from __future__ import annotations

from typing import Any

import torch

# The projections inside one MLP block. Named rather than discovered so that a
# renamed submodule fails loudly instead of silently sharing nothing.
MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")

PROTECTED_HEAD = 2   # never tie layers 0-1
PROTECTED_TAIL = 1   # never tie the final layer


def find_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """The decoder layer list, wherever this transformers release put it.

    Qwen3.5 is multimodal, so the text stack sits under a `language_model` in
    some releases and directly under `model` in others. Both appear in the
    versions we have run against, so this introspects instead of guessing.
    """
    candidates: list[torch.nn.ModuleList] = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.ModuleList):
            continue
        if "visual" in name or "vision" in name or ".mtp" in name:
            continue
        if not name.endswith("layers"):
            continue
        first = module[0] if len(module) else None
        if first is not None and hasattr(first, "mlp"):
            candidates.append(module)
    if not candidates:
        raise RuntimeError(
            "Could not locate the decoder layer list. Run "
            "`python scripts/01_inspect_model.py` and check the module tree."
        )
    # The text stack is the longest one that is not the vision tower.
    return max(candidates, key=len)


def sharing_groups(num_layers: int, factor: int) -> list[list[int]]:
    """Contiguous groups of layer indices to tie, honouring Middle-Cycle."""
    if factor < 2:
        return []
    body = list(range(PROTECTED_HEAD, num_layers - PROTECTED_TAIL))
    return [body[i : i + factor] for i in range(0, len(body), factor)]


def tie_mlps(
    model: torch.nn.Module, factor: int, *, init: str = "mean"
) -> dict[str, Any]:
    """Tie each group of ``factor`` MLP blocks to one shared block, in place.

    ``init='mean'`` averages the group's weights into the shared block;
    ``init='first'`` keeps the first block and discards the rest. Mean is the
    default because it is the standard cheap initializer and discarding 3 of 4
    learned blocks is strictly worse. Neither is permutation-aligned merging,
    which is what a real attempt would use -- see PLAN.md W6.

    Returns accounting: how many MLP params exist after tying, and how many the
    dense model had.
    """
    if init not in ("mean", "first"):
        raise ValueError(f"init must be 'mean' or 'first', got {init!r}")

    layers = find_decoder_layers(model)
    groups = sharing_groups(len(layers), factor)
    if not groups:
        return {"factor": factor, "groups": 0, "tied_layers": 0}

    dense_params = sum(
        p.numel()
        for layer in layers
        for name in MLP_PROJECTIONS
        for p in getattr(layer.mlp, name).parameters()
    )

    tied_layers = 0
    with torch.no_grad():
        for group in groups:
            if len(group) < 2:
                continue  # a trailing singleton shares with nobody
            anchor = layers[group[0]]
            for proj_name in MLP_PROJECTIONS:
                anchor_proj = getattr(anchor.mlp, proj_name)
                if init == "mean":
                    stacked = torch.stack([
                        getattr(layers[i].mlp, proj_name).weight.data.float()
                        for i in group
                    ])
                    anchor_proj.weight.data.copy_(
                        stacked.mean(dim=0).to(anchor_proj.weight.dtype)
                    )
                # Point every follower at the anchor's Parameter object. Same
                # storage => apply_recipe's data_ptr dedup counts it once.
                for i in group[1:]:
                    getattr(layers[i].mlp, proj_name).weight = anchor_proj.weight
            tied_layers += len(group) - 1

    shared_params = _unique_mlp_params(layers)
    return {
        "factor": factor,
        "init": init,
        "groups": len([g for g in groups if len(g) > 1]),
        "tied_layers": tied_layers,
        "mlp_params_dense": dense_params,
        "mlp_params_shared": shared_params,
        "mlp_params_saved": dense_params - shared_params,
    }


def _unique_mlp_params(layers: torch.nn.ModuleList) -> int:
    seen: set[int] = set()
    total = 0
    for layer in layers:
        for proj_name in MLP_PROJECTIONS:
            weight = getattr(layer.mlp, proj_name).weight
            if weight.data_ptr() in seen:
                continue
            seen.add(weight.data_ptr())
            total += weight.numel()
    return total


def untie(model: torch.nn.Module) -> int:
    """Give every tied MLP weight its own storage again.

    Call this after quantizing and before saving. `safetensors` refuses to write
    tensors that share memory, and transformers' workaround silently drops the
    duplicates -- which would produce a checkpoint with missing keys. Cloning
    costs disk, not accuracy: the values are identical, so the model evaluated
    is exactly the shared one.
    """
    layers = find_decoder_layers(model)
    seen: set[int] = set()
    cloned = 0
    with torch.no_grad():
        for layer in layers:
            for proj_name in MLP_PROJECTIONS:
                proj = getattr(layer.mlp, proj_name)
                pointer = proj.weight.data_ptr()
                if pointer not in seen:
                    seen.add(pointer)
                    continue
                proj.weight = torch.nn.Parameter(
                    proj.weight.data.clone(), requires_grad=proj.weight.requires_grad
                )
                cloned += 1
    return cloned


def format_sharing_report(report: dict[str, Any]) -> str:
    if not report.get("groups"):
        return "[sharing] none"
    saved_gb = report["mlp_params_saved"] * 2 / 1e9
    return (
        f"[sharing] {report['factor']}x MLP, init={report['init']}: "
        f"{report['groups']} groups, {report['tied_layers']} layers tied\n"
        f"          MLP params {report['mlp_params_dense']:,} -> "
        f"{report['mlp_params_shared']:,} "
        f"(-{report['mlp_params_saved']:,}, -{saved_gb:.2f} GB at bf16)"
    )
