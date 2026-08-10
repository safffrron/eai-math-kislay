"""Narrow PEFT compatibility helpers for a shared quantization environment."""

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


QUANT_DISPATCHERS = (
    "dispatch_eetq",
    "dispatch_aqlm",
    "dispatch_awq",
    "dispatch_gptq",
    "dispatch_hqq",
    "dispatch_inc",
    "dispatch_torchao",
)


def prepare_dense_lora_dispatch(model: Any, *, dispatch_module: Any | None = None) -> bool:
    """Bypass PEFT's irrelevant quantized dispatchers for a dense BF16 model.

    PEFT 0.18 calls every available quantization backend before its ordinary
    ``torch.nn.Linear`` fallback. Merely having GPTQModel or TorchAO installed
    can therefore raise an optional-backend compatibility error even though the
    target model is not quantized. Round 12 needs those packages elsewhere, so
    disabling their dispatch functions in this one dense-training process is
    safer than mutating the shared environment.
    """
    if is_runtime_quantized(model):
        return False
    if dispatch_module is None:
        from peft.tuners.lora import model as dispatch_module

    def not_applicable(*_args: Any, **_kwargs: Any) -> None:
        return None

    for name in QUANT_DISPATCHERS:
        if not hasattr(dispatch_module, name):
            raise RuntimeError(f"PEFT dense dispatch compatibility is missing {name}")
        setattr(dispatch_module, name, not_applicable)
    # Avoid eager BitsAndBytes imports at the start of PEFT's dispatcher list.
    dispatch_module.is_bnb_available = lambda: False
    dispatch_module.is_bnb_4bit_available = lambda: False
    return True
