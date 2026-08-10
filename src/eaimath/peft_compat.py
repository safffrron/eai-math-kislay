"""Narrow PEFT compatibility helpers for the shared GPTQ environment."""

from __future__ import annotations

from typing import Any


def is_runtime_quantized(model: Any) -> bool:
    """Return whether PEFT should treat ``model`` as a quantized runtime model."""
    if bool(getattr(model, "is_quantized", False)):
        return True
    if getattr(model, "quantization_method", None):
        return True
    config = getattr(model, "config", None)
    return bool(getattr(config, "quantization_config", None))


def prepare_dense_lora_dispatch(model: Any, *, dispatcher: Any | None = None) -> bool:
    """Bypass PEFT's irrelevant GPTQ dispatcher for a dense BF16 model.

    PEFT 0.18 probes its GPTQ dispatcher for every target module whenever the
    ``gptqmodel`` package is installed.  That availability probe additionally
    requires Optimum even when the target is an ordinary ``torch.nn.Linear``.
    Round 12 must retain GPTQModel for its later Bucket-B phase, so disabling
    the dispatcher in this one dense-training process is safer than mutating
    the shared environment.
    """
    if is_runtime_quantized(model):
        return False
    if dispatcher is None:
        from peft.tuners.lora import gptq as dispatcher

    dispatcher.is_gptqmodel_available = lambda: False
    return True
