"""Batched generation with the bookkeeping our metrics need.

``transformers.generate`` gives back padded token ids and nothing about *why*
each sequence stopped. For a thinking model that distinction is the whole game:
a sequence that ran out of budget is a different failure from one that finished
and got the answer wrong, and only the first is fixable by shortening CoT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from tqdm.auto import tqdm


@dataclass
class GenerationOutput:
    text: str
    num_prompt_tokens: int
    num_generated_tokens: int
    finished: bool  # True = emitted EOS; False = hit max_new_tokens
    prompt_token_ids: list[int] | None = None
    generated_token_ids: list[int] | None = None


def build_chat_prompts(tokenizer, prompts: Sequence[str], enable_thinking: bool | None = None):
    """Apply the chat template, passing ``enable_thinking`` only if supported."""
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking

    messages = [[{"role": "user", "content": p}] for p in prompts]
    try:
        return [tokenizer.apply_chat_template(m, **kwargs) for m in messages]
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return [tokenizer.apply_chat_template(m, **kwargs) for m in messages]


@torch.inference_mode()
def generate(
    model,
    tokenizer,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 65536,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    repetition_penalty: float = 1.0,
    batch_size: int = 8,
    enable_thinking: bool | None = None,
    desc: str = "generating",
) -> list[GenerationOutput]:
    chat_texts = build_chat_prompts(tokenizer, prompts, enable_thinking)
    do_sample = temperature > 0
    eos_ids = _eos_token_ids(model, tokenizer)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "do_sample": do_sample,
    }
    # HF has no presence_penalty; repetition_penalty is the available analogue.
    if repetition_penalty != 1.0:
        gen_kwargs["repetition_penalty"] = repetition_penalty
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)

    results: list[GenerationOutput] = []
    progress = tqdm(total=len(chat_texts), desc=desc, unit="ex")
    index = 0
    current_batch = batch_size

    try:
        while index < len(chat_texts):
            batch = chat_texts[index : index + current_batch]
            try:
                results.extend(
                    _run_batch(model, tokenizer, batch, gen_kwargs, eos_ids)
                )
            except Exception as exc:
                # A shared box means free VRAM changes under us, and long-CoT KV
                # cache grows with max_new_tokens. Back off rather than losing
                # an hour of completed work -- but only for genuine OOM; anything
                # else is a real bug and must surface.
                if not _is_oom(exc) or current_batch == 1:
                    raise
                torch.cuda.empty_cache()
                current_batch = max(1, current_batch // 2)
                progress.write(f"  OOM -> retrying at batch size {current_batch}")
                continue
            index += len(batch)
            progress.update(len(batch))
    finally:
        progress.close()

    return results


_OOM_TYPES = tuple(
    err
    for err in (
        getattr(torch, "OutOfMemoryError", None),
        getattr(torch.cuda, "OutOfMemoryError", None),
    )
    if err is not None
)


def _is_oom(exc: BaseException) -> bool:
    """True for out-of-memory failures only, across torch versions."""
    if _OOM_TYPES and isinstance(exc, _OOM_TYPES):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


@torch.inference_mode()
def _run_batch(model, tokenizer, batch, gen_kwargs, eos_ids) -> list[GenerationOutput]:
    inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

    outputs = model.generate(**inputs, **gen_kwargs)

    out: list[GenerationOutput] = []
    for row, prompt_tokens in zip(outputs, inputs["attention_mask"].sum(dim=1).tolist()):
        generated = row[prompt_len:]
        num_generated, finished = _measure_completion(generated, eos_ids)
        out.append(
            GenerationOutput(
                text=tokenizer.decode(generated[:num_generated], skip_special_tokens=True),
                num_prompt_tokens=int(prompt_tokens),
                num_generated_tokens=num_generated,
                finished=finished,
            )
        )
    return out


def _eos_token_ids(model, tokenizer) -> set[int]:
    ids: set[int] = set()
    config_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    for source in (config_eos, tokenizer.eos_token_id):
        if isinstance(source, int):
            ids.add(source)
        elif isinstance(source, (list, tuple)):
            ids.update(int(i) for i in source)
    return ids


def _measure_completion(generated: torch.Tensor, eos_ids: set[int]) -> tuple[int, bool]:
    """Length up to and including the first EOS, and whether one was found.

    Sequences that finish early are right-padded by ``generate``, so scanning for
    the first EOS is what separates a real stop from budget exhaustion.
    """
    if eos_ids:
        for position, token in enumerate(generated.tolist()):
            if token in eos_ids:
                return position + 1, True
    return int(generated.shape[0]), False
