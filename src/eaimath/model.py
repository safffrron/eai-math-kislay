"""Loading, inspecting and slimming the Qwen3.5-4B checkpoint.

Qwen3.5-4B is a hybrid multimodal model — 24 Gated DeltaNet (linear attention)
layers interleaved with 8 full-attention layers, plus a 24-block vision tower
and a multi-token-prediction head. For a text-only math benchmark the vision
tower and MTP head are never executed, so they are ~455M parameters (9.7% of the
checkpoint) of pure dead weight.

Exact class names and module paths for this architecture vary across
transformers releases, so everything here introspects the loaded module tree
rather than hardcoding paths. ``describe_model`` exists to dump ground truth
before we commit to any of it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import torch

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"

# First matching pattern wins, so order matters: `visual`/`mtp` must precede the
# generic `mlp`/`norm` patterns since those submodules contain MLPs too.
BUDGET_GROUPS: tuple[tuple[str, str], ...] = (
    ("vision", r"visual|vision"),
    ("mtp", r"(^|\.)mtp\."),
    ("embed", r"embed_tokens|lm_head"),
    ("linear_attn", r"linear_attn"),
    ("full_attn", r"self_attn"),
    ("mlp", r"\.mlp\."),
    ("norm", r"norm"),
)

# Tiny but precision-critical: the SSM recurrence dynamics. Keeping every one of
# these in fp32 costs ~3 MB, and quantizing them is what makes low-bit SSM
# quantization collapse.
SSM_SENSITIVE = r"A_log|dt_bias|conv1d|in_proj_a|in_proj_b"


@dataclass
class GroupStats:
    name: str
    num_tensors: int = 0
    num_params: int = 0
    num_bytes: int = 0
    examples: list[str] = field(default_factory=list)

    def add(self, name: str, tensor: torch.Tensor) -> None:
        self.num_tensors += 1
        self.num_params += tensor.numel()
        self.num_bytes += tensor.numel() * tensor.element_size()
        if len(self.examples) < 3:
            self.examples.append(name)


def _group_for(name: str) -> str:
    for group, pattern in BUDGET_GROUPS:
        if re.search(pattern, name):
            return group
    return "other"


def parameter_budget(state_dict: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Group every tensor by component and report params / bytes per group."""
    groups: dict[str, GroupStats] = {}
    for name, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        key = _group_for(name)
        groups.setdefault(key, GroupStats(key)).add(name, tensor)

    total_params = sum(g.num_params for g in groups.values())
    total_bytes = sum(g.num_bytes for g in groups.values())
    return {
        "total_params": total_params,
        "total_bytes": total_bytes,
        "total_gb": total_bytes / 1e9,
        "groups": {
            name: {
                "num_tensors": g.num_tensors,
                "num_params": g.num_params,
                "num_bytes": g.num_bytes,
                "gb": g.num_bytes / 1e9,
                "pct_params": 100 * g.num_params / total_params if total_params else 0.0,
                "examples": g.examples,
            }
            for name, g in sorted(groups.items(), key=lambda kv: -kv[1].num_params)
        },
    }


def format_budget(budget: dict[str, Any]) -> str:
    lines = [
        f"{'component':<16}{'params':>16}{'% params':>11}{'GB':>9}{'tensors':>9}",
        "-" * 61,
    ]
    for name, stats in budget["groups"].items():
        lines.append(
            f"{name:<16}{stats['num_params']:>16,}{stats['pct_params']:>10.1f}%"
            f"{stats['gb']:>9.3f}{stats['num_tensors']:>9}"
        )
    lines.append("-" * 61)
    lines.append(
        f"{'TOTAL':<16}{budget['total_params']:>16,}{100.0:>10.1f}%"
        f"{budget['total_gb']:>9.3f}"
    )
    return "\n".join(lines)


def load_model(
    model_id: str = DEFAULT_MODEL,
    dtype: str = "bfloat16",
    device_map: str | None = "auto",
    cache_dir: str | None = None,
):
    """Load the model, trying each plausible auto-class for this architecture.

    Qwen3.5 registers as ``Qwen3_5ForConditionalGeneration`` (multimodal). Which
    auto-class resolves it depends on the transformers version, so we try the
    likely ones in order and report which succeeded.
    """
    import transformers

    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype]

    kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "trust_remote_code": True,
    }
    if device_map is not None:
        kwargs["device_map"] = device_map
    if cache_dir:
        kwargs["cache_dir"] = cache_dir

    candidates = [
        "AutoModelForCausalLM",
        "AutoModelForImageTextToText",
        "AutoModelForVision2Seq",
        "AutoModel",
    ]
    errors: list[str] = []
    for class_name in candidates:
        auto_class = getattr(transformers, class_name, None)
        if auto_class is None:
            continue
        try:
            model = auto_class.from_pretrained(model_id, **kwargs)
            model.eval()
            print(f"[model] loaded {model_id} via {class_name}")
            return model
        except Exception as exc:  # noqa: BLE001 - we want the full error list
            errors.append(f"  {class_name}: {type(exc).__name__}: {exc}")

    raise RuntimeError(
        f"Could not load {model_id} with any auto-class.\n" + "\n".join(errors)
    )


def load_tokenizer(model_id: str = DEFAULT_MODEL, cache_dir: str | None = None):
    from transformers import AutoTokenizer

    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # required for correct batched generation
    return tokenizer


def describe_model(model: torch.nn.Module, max_depth: int = 3) -> dict[str, Any]:
    """Summarize the module tree — the ground truth we build stripping on."""
    tree: list[dict[str, Any]] = []
    for name, module in model.named_modules():
        depth = name.count(".")
        if name and depth <= max_depth:
            n_params = sum(p.numel() for p in module.parameters(recurse=True))
            tree.append(
                {
                    "path": name,
                    "class": type(module).__name__,
                    "depth": depth,
                    "num_params": n_params,
                }
            )

    state_dict = model.state_dict()
    sensitive = [n for n in state_dict if re.search(SSM_SENSITIVE, n)]
    return {
        "model_class": type(model).__name__,
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "module_tree": tree,
        "budget": parameter_budget(state_dict),
        "ssm_sensitive_tensors": {
            "count": len(sensitive),
            "num_params": sum(state_dict[n].numel() for n in sensitive),
            "names": sensitive[:20],
        },
        "state_dict_prefixes": sorted(
            {".".join(n.split(".")[:2]) for n in state_dict}
        ),
    }


def find_submodule(model: torch.nn.Module, pattern: str) -> list[str]:
    """Paths of modules whose name matches ``pattern`` and whose parent does not."""
    regex = re.compile(pattern)
    hits = [name for name, _ in model.named_modules() if name and regex.search(name)]
    # Keep only the shallowest match on each branch.
    return [h for h in hits if not any(h.startswith(o + ".") for o in hits)]


def strip_unused_modules(
    model: torch.nn.Module,
    drop_vision: bool = True,
    drop_mtp: bool = True,
) -> dict[str, Any]:
    """Delete text-irrelevant submodules in place; return what was removed.

    The vision tower and MTP head together are ~455M params. A text-only math
    eval never executes either: the ViT has no image inputs, and the MTP head is
    a speculative-decoding draft head that HF ``generate()`` does not call.
    """
    removed: list[dict[str, Any]] = []
    targets: list[str] = []
    if drop_vision:
        targets.append(r"(^|\.)(visual|vision_tower)$")
    if drop_mtp:
        targets.append(r"(^|\.)mtp$")

    for pattern in targets:
        for path in find_submodule(model, pattern):
            parent = model
            parts = path.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            child = getattr(parent, parts[-1], None)
            if child is None:
                continue
            n_params = sum(p.numel() for p in child.parameters(recurse=True))
            setattr(parent, parts[-1], None)
            removed.append({"path": path, "num_params": n_params})

    return {
        "removed": removed,
        "num_params_removed": sum(r["num_params"] for r in removed),
        "bytes_removed_bf16": 2 * sum(r["num_params"] for r in removed),
    }
