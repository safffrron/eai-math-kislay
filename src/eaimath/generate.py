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
    max_new_tokens: int = 32768,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    batch_size: int = 8,
    enable_thinking: bool | None = None,
    desc: str = "generating",
) -> list[GenerationOutput]:
    chat_texts = build_chat_prompts(tokenizer, prompts, enable_thinking)
    do_sample = temperature > 0
    eos_ids = _eos_token_ids(model, tokenizer)

    results: list[GenerationOutput] = []
    progress = tqdm(total=len(chat_texts), desc=desc, unit="ex")
    try:
        for start in range(0, len(chat_texts), batch_size):
            batch = chat_texts[start : start + batch_size]
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=False)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            prompt_len = inputs["input_ids"].shape[1]

            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": tokenizer.pad_token_id,
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)

            outputs = model.generate(**inputs, **gen_kwargs)

            for row, prompt_tokens in zip(outputs, inputs["attention_mask"].sum(dim=1).tolist()):
                generated = row[prompt_len:]
                num_generated, finished = _measure_completion(generated, eos_ids)
                results.append(
                    GenerationOutput(
                        text=tokenizer.decode(
                            generated[:num_generated], skip_special_tokens=True
                        ),
                        num_prompt_tokens=int(prompt_tokens),
                        num_generated_tokens=num_generated,
                        finished=finished,
                    )
                )
            progress.update(len(batch))
    finally:
        progress.close()

    return results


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
