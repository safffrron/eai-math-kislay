#!/usr/bin/env python3
"""Mandatory real Qwen3.5/PEFT suffix-backward smoke; CPU, no model download.

Tiny random weights test executable architecture/API/gradient contracts, not
4B quality or GPU kernels. Production models receive their own prefix audits.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import tempfile
from pathlib import Path

import torch

from eaimath.frontier37 import ARMS, target_modules
from eaimath.peft_compat import prepare_dense_lora_dispatch
from eaimath.recurrent37 import audit_prefix_replay


def module(script):
    spec = importlib.util.spec_from_file_location(script, Path("scripts") / f"{script}.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def tiny_qwen():
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    config = Qwen3_5Config(
        text_config={
            "vocab_size": 128, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 16, "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4, "max_position_embeddings": 4096,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.,
                                "partial_rotary_factor": 1., "mrope_section": [2, 3, 3]},
        },
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64,
                       "num_heads": 2, "out_hidden_size": 32, "patch_size": 2,
                       "spatial_merge_size": 1},
    )
    return Qwen3_5ForConditionalGeneration(config).eval()


def run_smoke():
    from peft import LoraConfig, PeftModel, get_peft_model
    from peft.tuners.lora.layer import LoraLayer

    torch.set_num_threads(2)
    torch.manual_seed(3737)
    cache_module, trainer = module("154_cache_round37"), module("155_train_round37")
    teacher = tiny_qwen()
    ids = torch.randint(8, 120, (160,))
    parity = audit_prefix_replay(teacher, ids, "cpu", (2,), chunk=16)
    raw = {"full_ids": ids, "window_start": 96, "window_stop": 160,
           "repeat_offsets": list(range(32, 64)), "record_id": "smoke:1", "example_id": "smoke",
           "split": "train", "correct": False, "finished": False, "region": "loop",
           "loop_onset": 128, "response_start": 0}
    keep = torch.arange(128)
    record = cache_module.teacher_record(teacher, raw, keep, keep, "cpu", 16, (3, 4), (2,))
    assert len(record["positions"]) <= 96
    results = {}
    full_parity = audit_prefix_replay(teacher, ids, "cpu", (2,), chunk=-1)
    full_record = cache_module.teacher_record(teacher, raw, keep, keep, "cpu", -1, (3, 4), (2,))
    for name, arm in ARMS.items():
        base = copy.deepcopy(teacher)
        prepare_dense_lora_dispatch(base)
        model = get_peft_model(base, LoraConfig(
            r=arm["rank"], lora_alpha=arm["rank"], lora_dropout=0., bias="none",
            task_type="CAUSAL_LM", target_modules=target_modules(arm["scope"]),
            exclude_modules=r".*(visual|mtp).*"))
        model.train()
        # Exercise a genuinely nonzero distillation gradient and an adapter in
        # the prefix; zero-initialized LoRA alone would test a trivial identity.
        with torch.no_grad():
            for key, value in model.named_parameters():
                if "lora_B" in key:
                    value.normal_(0, .01)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss, detail = trainer.record_loss(model, record, keep, arm, "cpu")
            assert torch.isfinite(loss), (name, detail)
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.requires_grad]
            assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), name
            assert any(g.abs().max() > 0 for g in grads), name
            optimizer.step()
        successful = {**record, "correct": True, "finished": True}
        with torch.no_grad():
            _, anchor = trainer.record_loss(model, successful, keep, arm, "cpu")
            _, nonloop = trainer.record_loss(model, {**record, "region": "finished_wrong_tail"}, keep, arm, "cpu")
        assert anchor["loop"] == 0., "correct mathematical repetition must not be penalized"
        assert nonloop["loop"] == 0., "non-loop mathematical repetition must not be penalized"
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        optimizer.zero_grad(set_to_none=True)
        full_loss, _ = trainer.record_loss(model, full_record, keep, arm, "cpu")
        full_loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), name
        assert any(g.abs().max() > 0 for g in grads), name
        model.gradient_checkpointing_disable()
        if arm["anchor_ce_weight"]:
            assert anchor["anchor_ce"] > 0
        changes = trainer.merge_for_validation(model)
        with torch.no_grad():
            merged_loss, _ = trainer.record_loss(model, record, keep, arm, "cpu")
        assert changes["changed_parameters"] > 0 and torch.isfinite(merged_loss)
        results[name] = {"loss": float(loss.detach()), "terms": detail, "backward": "PASS"}
    # The actual retained checkpoints use BF16, not just the FP32 oracle.
    bf16 = tiny_qwen().to(torch.bfloat16)
    bf16_parity = audit_prefix_replay(bf16, ids, "cpu", (2,), chunk=16)
    bf_record = cache_module.teacher_record(bf16, raw, keep, keep, "cpu", 16, (3, 4), (2,))
    bf_full_record = cache_module.teacher_record(bf16, raw, keep, keep, "cpu", -1, (3, 4), (2,))
    prepare_dense_lora_dispatch(bf16)
    bf16 = get_peft_model(bf16, LoraConfig(r=8, lora_alpha=8, task_type="CAUSAL_LM",
                                        target_modules=target_modules("all")))
    loss, _ = trainer.record_loss(bf16, bf_record, keep, ARMS["hart_joint_r8"], "cpu")
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in bf16.parameters() if p.grad is not None)
    bf16.zero_grad(set_to_none=True)
    bf16.train()
    bf16.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    full_loss, _ = trainer.record_loss(bf16, bf_full_record, keep, ARMS["hart_joint_r8"], "cpu")
    full_loss.backward()
    assert torch.isfinite(full_loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in bf16.parameters() if p.requires_grad)
    bf16.gradient_checkpointing_disable()
    # Zero LoRA is an exact identity after the BF16 deployment merge.
    assert trainer.merge_for_validation(bf16)["changed_parameters"] == 0
    # File -> PEFT reload -> actual submission-style merge must match the
    # training-side merge diagnostic, including factor upcasting and BF16 add.
    base = tiny_qwen().bfloat16()
    reload_base = copy.deepcopy(base)
    prepare_dense_lora_dispatch(base)
    adapted = get_peft_model(base, LoraConfig(r=8, lora_alpha=8, task_type="CAUSAL_LM",
                                            target_modules=target_modules("all")))
    with torch.no_grad():
        for name, value in adapted.named_parameters():
            if "lora_B" in name:
                value.normal_(0, .01)
            if value.requires_grad:
                value.data = value.data.bfloat16()
    with tempfile.TemporaryDirectory(prefix="r37-peft-roundtrip-") as directory:
        adapted.save_pretrained(directory, safe_serialization=True, save_embedding_layers=False)
        trainer.merge_for_validation(adapted)
        expected = {name.removeprefix("base_model.model."): layer.get_base_layer().weight.detach().clone()
                    for name, layer in adapted.named_modules() if isinstance(layer, LoraLayer)}
        loaded = PeftModel.from_pretrained(reload_base, directory)
        merged = loaded.merge_and_unload(safe_merge=True)
    modules = dict(merged.named_modules())
    assert expected and all(torch.equal(modules[name].weight, value) for name, value in expected.items())
    print(json.dumps({"status": "PASS", "architecture": "3 GDN + 1 full attention, tiny random Qwen3.5",
                      "serialized_bf16_merge": "EXACT", "full_sequence_checkpoint_backward": "PASS (all six arms)",
                      "full_sequence_parity": full_parity, "fp32_parity": parity,
                      "bf16_parity": bf16_parity, "arms": results}, indent=2))


if __name__ == "__main__":
    # Installed CUDA-only FLA/convolution packages must not hijack this CPU
    # model. This existing scoped helper restores all symbols afterwards.
    with module("145_smoke_round35").cpu_qwen35_kernels():
        run_smoke()
