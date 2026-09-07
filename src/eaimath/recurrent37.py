"""Full-prefix replay with autograd-safe Qwen3.5 recurrent cache writes.

The pinned Transformers cache preserves static storage with copy_ for decode.
Backward through a multi-token suffix still needs the old initial state. Clone
that storage before updating it; never mutate a tensor saved by autograd.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch


@contextmanager
def differentiable_cache(cache):
    patched = []
    if cache is not None:
        for layer in cache.layers:
            for name, states_name in (
                ("update_recurrent_state", "recurrent_states"),
                ("update_conv_state", "conv_states"),
            ):
                if not hasattr(layer, states_name):
                    continue
                original = getattr(layer, name)
                had_override = name in vars(layer)
                old_override = vars(layer).get(name)
                def update(states, state_idx=0, *args, _layer=layer,
                           _states=states_name, _original=original, **kwargs):
                    entries = getattr(_layer, _states)
                    if entries.get(state_idx) is not None:
                        entries[state_idx] = entries[state_idx].clone()
                    return _original(states, state_idx, *args, **kwargs)
                setattr(layer, name, update)
                patched.append((layer, name, had_override, old_override))
    try:
        yield
    finally:
        for layer, name, had_override, old_override in reversed(patched):
            if had_override:
                setattr(layer, name, old_override)
            else:
                delattr(layer, name)


def prefill(model, ids, device, chunk=2048):
    if chunk < 0:
        raise ValueError("full replay (-1) must not call cached prefill")
    cache = None
    # no_grad creates ordinary tensors that can subsequently be used in a
    # differentiable suffix. inference_mode tensors cannot be saved for backward.
    with torch.no_grad():
        step = chunk if chunk else max(1, len(ids))
        for start in range(0, len(ids), step):
            stop = min(len(ids), start + step)
            output = model(
                input_ids=ids[start:stop].long().to(device)[None],
                attention_mask=torch.ones(1, stop, dtype=torch.long, device=device),
                position_ids=torch.arange(start, stop, device=device)[None],
                past_key_values=cache, use_cache=True, logits_to_keep=1,
            )
            cache = output.past_key_values
            if cache is None:
                raise RuntimeError("Qwen3.5 did not return recurrent/KV prefix state")
    return cache


@torch.no_grad()
def audit_prefix_replay(model, ids, device, readout_layers=(), chunk=2048):
    """Compare actual suffix logits and recurrent readouts with complete replay.

    Try a single prefill if chunked replay disagrees, then reject caching in
    favor of repeatable full replay (-1). Nonrepeatable full replay still fails.
    """
    from .frontier37 import gdn_readout_modules

    ids = ids.long()
    if len(ids) < 64:
        raise ValueError("prefix audit requires at least 64 tokens")
    suffix = min(128, len(ids) // 3)
    start = len(ids) - suffix
    positions = torch.linspace(0, suffix - 1, 16, device=device).long().unique()
    def capture(cached, step):
        cache = prefill(model, ids[:start], device, step) if cached else None
        offset = 0 if cached else start
        readouts, handles = {}, []
        for layer, module in gdn_readout_modules(model, readout_layers):
            def hook(_module, inputs, layer_index=layer):
                readouts[layer_index] = inputs[0][0, positions + offset].detach().float().cpu()
            handles.append(module.register_forward_pre_hook(hook))
        try:
            out = model(
                input_ids=(ids[start:] if cached else ids).to(device)[None],
                attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=device),
                position_ids=torch.arange(start if cached else 0, len(ids), device=device)[None],
                past_key_values=cache, use_cache=False, logits_to_keep=positions + offset,
            )
            logits = out.logits.detach().float().cpu()
        finally:
            for handle in handles:
                handle.remove()
        return logits, readouts
    full, reference = capture(False, 0)
    reports = []
    for step in (() if chunk == -1 else dict.fromkeys((chunk, 0))):
        logits, fields = capture(True, step)
        relative = float((logits - full).norm() / full.norm().clamp_min(1e-8))
        errors = {str(k): float((fields[k] - v).norm() / v.norm().clamp_min(1e-8))
                  for k, v in reference.items()}
        row = {"tokens": len(ids), "chunk": step, "logit_relative_error": relative,
               "readout_relative_errors": errors, "max_readout_relative_error": max(errors.values(), default=0)}
        reports.append(row)
        if relative <= .02 and row["max_readout_relative_error"] <= .02:
            return {"status": "PASS", "selected_chunk": step, "attempts": reports}
    # Never bless a mismatched cache or shorten the context. Repeat the actual
    # full-sequence path to check reproducibility, then use that path everywhere.
    logits, fields = capture(False, 0)
    relative = float((logits - full).norm() / full.norm().clamp_min(1e-8))
    errors = {str(k): float((fields[k] - v).norm() / v.norm().clamp_min(1e-8))
              for k, v in reference.items()}
    row = {"tokens": len(ids), "chunk": -1, "mode": "full_sequence",
           "logit_relative_error": relative, "readout_relative_errors": errors,
           "max_readout_relative_error": max(errors.values(), default=0)}
    reports.append(row)
    if relative <= .02 and row["max_readout_relative_error"] <= .02:
        return {"status": "PASS", "selected_chunk": -1, "mode": "full_sequence",
                "cache_rejected": chunk != -1, "attempts": reports}
    raise RuntimeError(f"Qwen full replay failed the 2% reproducibility contract: {reports}")
