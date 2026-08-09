"""GPTQModel loading adapter for the existing Hugging Face evaluation loop.

GPTQModel's public object deliberately wraps the underlying Transformers model.
It exposes ``generate`` but does not promise every attribute that
``eaimath.generate`` uses (notably ``device`` and ``generation_config``).  This
small adapter keeps that compatibility boundary in one place.
"""

from __future__ import annotations

from typing import Any

import torch


class GPTQGenerationAdapter:
    """Expose GPTQModel through the subset of ``PreTrainedModel`` we evaluate."""

    def __init__(self, wrapped: Any, device: str):
        self.wrapped = wrapped
        self.device = torch.device(device)
        inner = getattr(wrapped, "model", None)
        self.generation_config = getattr(inner, "generation_config", None)

    def generate(self, *args, **kwargs):
        return self.wrapped.generate(*args, **kwargs)


def load_gptq_for_generation(model_path: str, device: str) -> GPTQGenerationAdapter:
    """Load a packed GPTQModel checkpoint on one device for deterministic eval."""
    try:
        from gptqmodel import GPTQModel
    except ImportError as exc:
        raise RuntimeError(
            "The gptqmodel backend is not installed. Run "
            "`pip install -e '.[round8]'` in the project environment."
        ) from exc

    wrapped = GPTQModel.load(model_path, device=device)
    return GPTQGenerationAdapter(wrapped, device)
