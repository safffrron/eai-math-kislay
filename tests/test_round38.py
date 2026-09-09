import importlib.util
import json
from pathlib import Path

import pytest
import torch

from eaimath.frontier38 import make_qlinear, make_centroid_linear, unpack_entry, atomic_torch, SCHEDULES

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("levels", [3,4,8,16])
def test_real_codebook_roundtrip_and_gradients(levels, tmp_path):
    torch.manual_seed(38)
    linear = torch.nn.Linear(32,16,bias=False).bfloat16()
    q = make_qlinear(linear, levels, group=16)
    loss = q(torch.randn(2,32).bfloat16()).float().square().mean()
    loss.backward()
    assert q.master.grad is not None and q.centers.grad is not None
    entry = q.entry()
    path = tmp_path / "entry.pt"
    atomic_torch(path, entry)
    restored = unpack_entry(torch.load(path, weights_only=False))
    assert torch.equal(restored, q.quantized().detach())
    global_layer = make_centroid_linear(linear, entry)
    x = torch.randn(2,32).bfloat16()
    assert torch.equal(global_layer(x), q(x))
    global_layer(x).float().square().mean().backward()
    assert global_layer.centers.grad.abs().sum() > 0


def test_same_final_representation_equal_stage_count():
    assert SCHEDULES["direct"][-1] == SCHEDULES["progressive"][-1] == (3,3,8)
    assert len(SCHEDULES["direct"]) == len(SCHEDULES["progressive"]) == 3


@pytest.mark.parametrize("kind", ["flat", "mapping", "batch_encoding", "tensor"])
def test_a_text_ids_normalizes_chat_template_return(kind):
    from transformers import BatchEncoding
    prompt = list(range(128))
    encoded = {"flat": prompt, "mapping": {"input_ids": [prompt]},
               "batch_encoding": BatchEncoding({"input_ids": prompt, "attention_mask": [1]*128}),
               "tensor": torch.tensor([prompt])}[kind]

    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return encoded

        def encode(self, *args, **kwargs):
            return [200, 201]

    row = {"problem": "1+1?", "answer": "2", "solutions": [r"\\boxed{2}"]}
    ids = script("162_learn_round38_a").text_ids(Tokenizer(), row, 129)
    assert ids.dtype == torch.long
    assert ids.tolist() == prompt + [200]


def test_failed_prefix_never_supervised():
    worker = script("163_repair_round38")
    row = worker.supervised_record("p", [1,2,3], [4,5,6,7], {4,6,7}, 3, "repair")
    assert row["positions"] == [2,4,5]
    assert row["targets"] == [4,6,7]
    assert row["ids"] == [1,2,3,4,5,6,7]
    assert worker.supervised_record("p", [1], [2], {2}, 2, "repair") is None


def test_runner_has_unique_stages_accepts_three_gpus(tmp_path, monkeypatch):
    import argparse
    module = script("165_run_round38")
    monkeypatch.chdir(tmp_path)
    runner = module.Runner(argparse.Namespace(gpus="1,2,3", traces=Path("data/traces.jsonl")))
    assert len(runner.tasks) == len(set(runner.tasks))
    assert "a_progressive_local_signal" in runner.tasks
    assert runner.env.get("CUDA_VISIBLE_DEVICES") is None
    with pytest.raises(ValueError):
        module.Runner(argparse.Namespace(gpus="1,1", traces=Path("traces")))


def test_near_duplicate_exclusion():
    ex = script("161_prepare_round38").Exclusion()
    ex.add("For positive integers x and y, determine the largest value of x squared plus y squared.")
    assert ex.contains("For positive integers x and y determine the largest value of x squared plus y squared")
    assert not ex.contains("Evaluate the cosine integral on the interval zero to pi")


def test_repair_population_is_matched_and_problem_disjoint(tmp_path, monkeypatch):
    from types import SimpleNamespace
    module = script("163_repair_round38")
    monkeypatch.setattr(module, "DATA", tmp_path / "data")
    monkeypatch.setattr(module, "EVIDENCE", tmp_path / "evidence")
    base = tmp_path / "base.ptz"
    monkeypatch.setattr(module, "XGDN", base)
    Path(str(base)+".keep_ids.json").write_text(json.dumps(list(range(1024))))
    directory = module.EVIDENCE / "repairs/shard0of1"
    directory.mkdir(parents=True)
    for i in range(128):
        row = {"example_id": f"failure{i}", "attempts": [
            {"cut": cut, "correct": True, "finished": True, "prefix_ids": [1]*(cut+8),
             "continuation_ids": list(range(128,700))} for cut in (0,128)]}
        (directory / f"{i}.json").write_text(json.dumps(row))
    rollouts = tmp_path / "rollouts.jsonl"
    module.write_rows(rollouts, [{"example_id": f"anchor{i}", "correct": True, "finished": True,
                               "prompt_token_ids": [1,2], "generated_token_ids": list(range(128,700))} for i in range(64)])
    module.assemble(SimpleNamespace(rollouts=rollouts))
    report = json.loads((module.EVIDENCE / "repair-yield.json").read_text())
    assert report["adequate"] and report["matched_unique_repairs"] == 128
    for split in ("train", "val"):
        full = module.read_rows(module.DATA / f"b_full_solution_{split}.jsonl")
        repair = module.read_rows(module.DATA / f"b_prefix_repair_{split}.jsonl")
        assert [r["example_id"] for r in full] == [r["example_id"] for r in repair]
        assert [len(r["targets"]) for r in full] == [len(r["targets"]) for r in repair]
    train = module.read_rows(module.DATA / "b_prefix_repair_train.jsonl")
    val = module.read_rows(module.DATA / "b_prefix_repair_val.jsonl")
    assert not {r["example_id"] for r in train} & {r["example_id"] for r in val}
