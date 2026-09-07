"""vLLM generation backend — the fix for our eval throughput problem.

The HF path runs a fixed batch until *every* sequence in it stops. With a 43%
truncation rate and a 32k cap, one long sequence pins the whole batch for 32,768
steps while the other 15 sit finished and padded. That is why a 50-problem shard
took ~4 hours.

vLLM's continuous batching retires finished sequences immediately and admits new
ones, and paged attention removes the `torch.cat` cache-regrowth spike entirely.
For this workload — high variance in output length, long tails — that is worth
roughly an order of magnitude.

Optional dependency: ``pip install -e '.[vllm]'``. The HF backend in
``generate.py`` stays the reference implementation and always works.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from .generate import GenerationOutput, build_chat_prompts


def _checkpoint_dtype(model_path: str) -> str:
    """Use FP16 activations for GPTQ; retain BF16 for the established RTN path."""
    # Official ParoQuant checkpoints use an FP16 activation kernel and can be
    # addressed by a remote Hugging Face id, before a local config exists.
    if "paro" in model_path.lower():
        return "float16"
    root = Path(model_path)
    quantize_config = root / "quantize_config.json"
    if quantize_config.is_file():
        try:
            config = json.loads(quantize_config.read_text())
            if config.get("bits") in (2, 3, 4, 8):
                return "float16"
        except (OSError, json.JSONDecodeError):
            pass

    model_config = root / "config.json"
    if model_config.is_file():
        try:
            config = json.loads(model_config.read_text())
            quantization = config.get("quantization_config") or {}
            if str(quantization.get("quant_method", "")).lower() in {"gptq", "paroquant"}:
                return "float16"
        except (OSError, json.JSONDecodeError):
            pass
    return "bfloat16"


def is_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("vllm") is not None


def build_sampling_params(
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    presence_penalty: float,
    repetition_penalty: float,
    seed: int,
    allowed_token_ids: Sequence[int] | None = None,
    stop_token_ids: Sequence[int] | None = None,
):
    """Build the exact vLLM sampling contract used by the evaluation runner.

    Keeping this construction separate lets setup scripts validate all kwargs
    against the installed vLLM release without allocating a GPU or loading a
    model.  The per-request seed is intentional: engine seeding alone is not a
    sufficient contract when an engine may serve multiple requests.
    """
    from vllm import SamplingParams

    sampling_kwargs = dict(
        max_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p if temperature > 0 else 1.0,
        top_k=top_k if temperature > 0 else -1,
        presence_penalty=presence_penalty,
        repetition_penalty=repetition_penalty,
        seed=seed,
    )
    if stop_token_ids:
        sampling_kwargs["stop_token_ids"] = sorted(
            {int(value) for value in stop_token_ids}
        )
    if allowed_token_ids:
        # Construct a tiny instance first so unsupported kwargs fail without
        # copying a 30k-id list or building the inference engine.
        try:
            SamplingParams(**sampling_kwargs, allowed_token_ids=[0])
        except TypeError as exc:
            raise RuntimeError(
                "This vLLM build does not accept SamplingParams(allowed_token_ids=...), "
                "so the vocabulary-restriction probe cannot run here. Drop "
                "--vocab-size to run everything else.\n"
                f"  underlying error: {exc}"
            ) from exc
        sampling_kwargs["allowed_token_ids"] = list(allowed_token_ids)

    return SamplingParams(**sampling_kwargs)


def generate_vllm(
    model_path: str,
    tokenizer,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 65536,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    enable_thinking: bool | None = None,
    gpu_memory_utilization: float = 0.90,
    max_model_len: int | None = None,
    seed: int = 0,
    allowed_token_ids: Sequence[int] | None = None,
    stop_token_ids: Sequence[int] | None = None,
    enforce_eager: bool = False,
    max_num_seqs: int | None = None,
    record_token_ids: bool = False,
    llm=None,
) -> tuple[list[GenerationOutput], object]:
    """Generate with vLLM, returning the same records as the HF backend.

    Returns ``(outputs, llm)`` so the engine can be reused across calls — engine
    startup costs ~1-2 min, which matters when sweeping recipes.
    """
    from vllm import LLM

    chat_texts = build_chat_prompts(tokenizer, prompts, enable_thinking)

    if llm is None:
        longest_prompt = max(len(tokenizer(t)["input_ids"]) for t in chat_texts)
        if max_model_len is None:
            # Headroom over the longest prompt so no request is rejected outright.
            max_model_len = max_new_tokens + longest_prompt + 256
        engine_kwargs = dict(
            model=model_path,
            # vLLM 0.19 GPTQ kernels support FP16 activations. The dense base
            # model and our RTN-value checkpoints remain on their proven BF16 path.
            dtype=_checkpoint_dtype(model_path),
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=True,
            seed=seed,
        )
        if enforce_eager:
            engine_kwargs["enforce_eager"] = True
        if max_num_seqs is not None:
            engine_kwargs["max_num_seqs"] = int(max_num_seqs)
        llm = LLM(**engine_kwargs)

    sampling = build_sampling_params(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        presence_penalty=presence_penalty,
        repetition_penalty=repetition_penalty,
        seed=seed,
        allowed_token_ids=allowed_token_ids,
        stop_token_ids=stop_token_ids,
    )

    results: list[GenerationOutput] = []
    for request, chat_text in zip(llm.generate(list(chat_texts), sampling), chat_texts):
        completion = request.outputs[0]
        results.append(
            GenerationOutput(
                text=completion.text,
                num_prompt_tokens=len(request.prompt_token_ids),
                num_generated_tokens=len(completion.token_ids),
                # vLLM reports this directly, so unlike the HF path we do not
                # have to infer termination by scanning for EOS.
                finished=completion.finish_reason != "length",
                prompt_token_ids=list(request.prompt_token_ids) if record_token_ids else None,
                generated_token_ids=list(completion.token_ids) if record_token_ids else None,
            )
        )
    return results, llm
