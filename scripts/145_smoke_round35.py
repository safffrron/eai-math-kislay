#!/usr/bin/env python3
"""Offline tiny-model AutoRound/physical-code smoke test; no model download."""
import argparse
import importlib.util
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from eaimath.frontier35 import (exact_rounding_entry, peft_merged_weight, text_quantization_view,
                               single_sequence_ids, unpadded_hybrid_quantization_hooks)


@contextmanager
def cpu_qwen35_kernels():
    """Use native Torch fallbacks ONLY for this disposable CPU smoke model.

    Qwen independently selects installed FLA/causal-conv kernels, even if its
    aggregate fast-path warning says "falling back to torch". Those kernels
    cannot accept CPU tensors. Scope the overrides to model construction and
    this test; production CUDA workers keep their normal fast kernels.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    with patch.multiple(qwen, FusedRMSNormGated=None, causal_conv1d_fn=None,
                        causal_conv1d_update=None, chunk_gated_delta_rule=None,
                        fused_recurrent_gated_delta_rule=None, is_fast_path_available=False):
        yield


def check_tokenizer(tokenizer):
    from eaimath.data import MATH_PROMPT
    messages = [{"role": "user", "content": MATH_PROMPT.format(problem="What is 1 + 1?")}]
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    prompt = single_sequence_ids(encoded)
    response = single_sequence_ids(tokenizer("The answer is 2.", add_special_tokens=False))
    trajectory = torch.tensor(prompt + response, dtype=torch.int32)
    assert trajectory.ndim == 1 and len(trajectory) == len(prompt) + len(response)
    print(f"R35 tokenizer -> trajectory: PASS ({type(encoded).__name__}, {len(prompt)} prompt tokens)")


def check_peft_merge(model):
    """Actual file -> PEFT -> BF16 merge, with the same full module keys as R35."""
    from peft import LoraConfig, PeftModel
    from safetensors.torch import save_file
    from eaimath.peft_compat import prepare_dense_lora_dispatch
    selected = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ".mlp." in n}
    weights, expected = {}, {}
    for name, module in selected.items():
        a = (torch.randn(2, module.in_features)*.03).bfloat16()
        b = (torch.randn(module.out_features, 2)*.03).bfloat16()
        weights[f"base_model.model.{name}.lora_A.weight"] = a
        weights[f"base_model.model.{name}.lora_B.weight"] = b
        expected[name] = peft_merged_weight(module.weight, a, b)
    with tempfile.TemporaryDirectory(prefix="r35-peft-smoke-") as path:
        config = LoraConfig(r=2, lora_alpha=2, target_modules=list(selected), bias="none", inference_mode=True)
        config.base_model_name_or_path = "Qwen/Qwen3.5-4B"
        config.save_pretrained(path)
        save_file(weights, str(Path(path) / "adapter_model.safetensors"), metadata={"format": "pt"})
        prepare_dense_lora_dispatch(model)
        adapted = PeftModel.from_pretrained(model, path)
        merged = adapted.merge_and_unload(safe_merge=True)
    modules = dict(merged.named_modules())
    for name, target in expected.items():
        assert torch.equal(modules[name].weight, target), f"PEFT merge mismatch: {name}"
    print(f"R35 actual PEFT file/load/merge: EXACT ({len(expected)} matrices)")
    return merged


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qwen35", action="store_true")
    p.add_argument("--iters", type=int, choices=[0, 2], default=2)
    p.add_argument("--tokenizer", type=Path, help="also check the retained source tokenizer (local files only)")
    a = p.parse_args()
    if a.tokenizer:
        from transformers import AutoTokenizer
        check_tokenizer(AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True))
    with cpu_qwen35_kernels() if a.qwen35 else nullcontext():
        run_smoke(a)


def run_smoke(a):
    torch.manual_seed(3501)
    torch.set_float32_matmul_precision("highest")
    from auto_round import AutoRound
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({str(i): i for i in range(256)}, unk_token="0")),
        unk_token="0", bos_token="1", eos_token="2", pad_token="0")
    tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    check_tokenizer(tokenizer)
    if a.qwen35:
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
        config = Qwen3_5Config(text_config={
            "vocab_size": 256, "hidden_size": 128, "intermediate_size": 256,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 32, "linear_num_value_heads": 4, "linear_num_key_heads": 4,
            "linear_key_head_dim": 32, "linear_value_head_dim": 32,
            "layer_types": ["linear_attention", "full_attention"],
        }, vision_config={"depth": 1, "hidden_size": 128, "intermediate_size": 256,
                          "num_heads": 4, "out_hidden_size": 128, "num_position_embeddings": 256})
        model = Qwen3_5ForConditionalGeneration(config).bfloat16().eval()
        probe = torch.arange(3, 67)[None]
        with torch.inference_mode():
            expected = model(input_ids=probe, use_cache=False).logits
            original = model
            model = text_quantization_view(original)
            actual = model(input_ids=probe, use_cache=False).logits
        assert model.model is original.model.language_model and model.lm_head is original.lm_head
        assert torch.equal(expected, actual), "text calibration view changed model forward"
        spec = importlib.util.spec_from_file_location("r35_capture_smoke", Path(__file__).with_name("141_capture_round35.py"))
        capture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(capture)
        context = torch.arange(1100) % 250 + 3
        full = capture.forward(original, context, "cpu", False)
        cached = capture.forward(original, context, "cpu", True)
        relative_error = float((full-cached).norm()/full.norm().clamp_min(1e-8))
        assert relative_error < .02, f"hybrid full-context cache parity failed: {relative_error}"
        print(f"R35 native Qwen calibration view: EXACT; 1100-token cached/full logit relative error={relative_error:.6f}")
        model = text_quantization_view(check_peft_merge(original))
    else:
        from transformers import LlamaConfig, LlamaForCausalLM
        model = LlamaForCausalLM(LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256,
                                           num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)).bfloat16().eval()
    targets = {name: {"bits": 4, "group_size": 128, "sym": True}
               for name, m in model.named_modules() if isinstance(m, torch.nn.Linear)
               and (".mlp." in name or (".linear_attn." in name and "in_proj_a" not in name and "in_proj_b" not in name))}
    layers = {name: {"bits": 16} for name, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    layers.update(targets)
    hooks = unpadded_hybrid_quantization_hooks(model) if a.qwen35 else []
    torch.manual_seed(3501)
    # AutoRound's optimized-RTN block cache removes integer-valued mask lists;
    # a binary float mask preserves exactly the same validity semantics.
    data = [{"input_ids": torch.randint(3, 256, (1, 64)),
             "attention_mask": torch.ones(1, 64, dtype=torch.float32)} for _ in range(4)]
    compressor = AutoRound(model=model, tokenizer=tokenizer, scheme="W4A16", layer_config=layers,
                           dataset=DataLoader(data, batch_size=None), iters=a.iters, seqlen=64, nsamples=4,
                           batch_size=2, group_size=128, sym=True, scale_dtype="bf16", seed=3501,
                           enable_torch_compile=False, low_gpu_mem_usage=True, low_cpu_mem_usage=False,
                           device_map="cpu", enable_alg_ext=True,
                           **({"enable_norm_bias_tuning": False, "enable_quanted_input": True} if a.iters else {}))
    model, _ = compressor.quantize()
    for handle in hooks:
        handle.remove()
    modules = dict(model.named_modules())
    for name in targets:
        layer = modules[name]
        assert layer.bits == 4 and layer.scale is not None, f"skipped target {name}"
        exact_rounding_entry(layer.weight, layer.scale, layer.zp)
    print(f"R35 official AutoRound -> exact physical code capture: PASS ({len(targets)} tiny matrices, iters={a.iters})")


if __name__ == "__main__":
    main()
