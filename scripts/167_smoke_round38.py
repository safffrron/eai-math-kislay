#!/usr/bin/env python3
"""Small real-Qwen architecture/gradient/codec smoke, not a 4B quality test."""
import copy
import importlib.util
import tempfile
from pathlib import Path

import torch

from eaimath.frontier38 import *


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path("scripts") / (name+".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def smoke():
    torch.set_num_threads(2)
    torch.manual_seed(38)
    # Exercise the actual installed Transformers chat-template return contract,
    # without downloading a tokenizer or requiring pytest on Pandu.
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    backend = Tokenizer(WordLevel({"[UNK]": 0, "prompt": 1}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = "{{ messages[0]['content'] }}"
    ids = module("162_learn_round38_a").text_ids(tokenizer,
        {"problem": "prompt "*130, "answer": "2", "solutions": [r"\boxed{2}"]}, 128)
    assert ids.tolist() == [1]*128, "training chat-template tokenization changed IDs"
    # Learned centroids can approach zero while latent weights remain larger.
    # Arithmetic STE cancellation previously broke exact export after 512 steps.
    tiny = make_qlinear(torch.nn.Linear(16, 2, bias=False).bfloat16(), 3, group=16,
                        master=torch.full((2, 16), 1e-5),
                        centers=torch.tensor([[-.001, 1e-12, .001]]).repeat(2, 1))
    assert torch.equal(tiny.quantized(), unpack_entry(tiny.entry()))
    tiny.quantized().float().sum().backward()
    assert torch.equal(tiny.master.grad, torch.ones_like(tiny.master))
    assert torch.equal(tiny.centers.grad, torch.tensor([[0., 4., 0.]]).repeat(2, 1))
    for levels in (3, 4, 8, 16):
        base = torch.nn.Linear(32, 64, bias=False).bfloat16()
        q = make_qlinear(base, levels, group=16)
        optimizer = torch.optim.AdamW(q.parameters(), lr=1e-3)
        x = torch.randn(2, 16, 32).bfloat16()
        before = q.master.detach().clone()
        for _ in range(2):
            optimizer.zero_grad()
            loss = (q(x).float()-base(x).float()).square().mean()
            loss.backward()
            assert q.master.grad is not None and q.master.grad.abs().max() > 0
            assert q.centers.grad is not None and q.centers.grad.abs().max() > 0
            optimizer.step()
        assert not torch.equal(before, q.master)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "entry.pt"
            atomic_torch(path, q.entry())
            entry = torch.load(path, weights_only=False)
            assert torch.equal(unpack_entry(entry), q.quantized().detach()), levels
    teacher = module("160_smoke_round37_qwen").tiny_qwen().bfloat16()
    teacher.requires_grad_(False)
    student = copy.deepcopy(teacher)
    # Different upstream embedding exercises student-input / teacher-target alignment.
    with torch.no_grad():
        student.get_input_embeddings().weight.mul_(.99)
    names = [n for n, m in student.named_modules() if eligible(n, m)]
    for name in names:
        set_module(student, name, make_qlinear(student.get_submodule(name), levels_for(name, (3,3,8)), group=16))
    ids = torch.randint(8, 120, (48,))
    r = capture_group(teacher, ids, 0, 4)
    r["student_input"] = capture_group(student, ids, 0, 4, False)["input"]
    assert not torch.equal(r["input"], r["student_input"])
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=1e-4)
    for _ in range(2):
        opt.zero_grad()
        loss = group_loss(language(student).layers, r, "cpu")
        assert torch.isfinite(loss)
        loss.backward()
        assert all(student.get_submodule(n).master.grad is not None for n in names)
        opt.step()
    from peft import LoraConfig, get_peft_model
    from eaimath.peft_compat import prepare_dense_lora_dispatch
    from eaimath.frontier37 import target_modules
    for name in names:
        q = student.get_submodule(name)
        linear = torch.nn.Linear(q.in_features, q.out_features, bias=False).bfloat16()
        set_module(student, name, make_centroid_linear(linear, q.entry()))
    student.train()
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    loss = student(input_ids=ids[None], use_cache=False, logits_to_keep=torch.arange(16,32)).logits.float().square().mean()
    loss.backward()
    assert all(student.get_submodule(n).centers.grad is not None for n in names)
    base = copy.deepcopy(teacher)
    prepare_dense_lora_dispatch(base)
    adapted = get_peft_model(base, LoraConfig(r=8, lora_alpha=8, task_type="CAUSAL_LM", target_modules=target_modules("all")))
    adapted.train()
    adapted.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    repair = module("163_repair_round38")
    row = repair.supervised_record("tiny", list(range(10,30)), list(range(30,80)), set(range(128)), 32, "repair")
    assert row["positions"][0] == 19 and row["targets"][0] == 30
    loss = module("164_train_round38_b").record_loss(adapted, row, "cpu")
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in adapted.parameters() if p.grad is not None)
    ex = module("161_prepare_round38").Exclusion()
    ex.add("Find the sum of all positive integers n such that n squared is less than 900.")
    assert ex.contains("Find the sum of all positive integers n such that n squared is less than 901.")
    assert not ex.contains("Compute a definite integral of cosine over the unit interval")
    print("R38 smoke PASS: real chat-template tokenization; 3/4/8/16-level codec exact; latent/centroid updates; native 3-GDN+attention backward; exact-prefix labels; PEFT checkpointed backward")


if __name__ == "__main__":
    with module("145_smoke_round35").cpu_qwen35_kernels():
        smoke()
