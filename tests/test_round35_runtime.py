"""Runtime regressions from Pandu: tokenizer mappings, CPU kernels, resume."""
import importlib.util
import json
import os
import subprocess
import sys
from collections import UserDict
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BatchEncoding

from eaimath.frontier35 import sha256, single_sequence_ids

REPO = Path(__file__).resolve().parents[1]


def script(stem):
    spec = importlib.util.spec_from_file_location(stem, REPO / "scripts" / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("encoded", [
    [1, 2, 3], (1, 2, 3), [[1, 2, 3]], np.array([1, 2, 3]),
    torch.tensor([1, 2, 3]), torch.tensor([[1, 2, 3]]),
    {"input_ids": [1, 2, 3]}, UserDict(input_ids=[1, 2, 3]),
    BatchEncoding({"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}),
    BatchEncoding({"input_ids": torch.tensor([[1, 2, 3]])}),
])
def test_single_sequence_preserves_exact_tokens(encoded):
    assert single_sequence_ids(encoded) == [1, 2, 3]


@pytest.mark.parametrize("encoded", [
    [], {}, None, "123", 123, [[1], [2]], [[[1, 2]]],
    [1.5, 2.0], [True, False], [-1, 2], torch.ones(2, 3, dtype=torch.long),
])
def test_single_sequence_rejects_ambiguous_or_invalid_tokens(encoded):
    with pytest.raises(ValueError):
        single_sequence_ids(encoded)


def test_empty_response_can_still_be_excluded_by_trajectory_builder():
    assert single_sequence_ids(BatchEncoding({"input_ids": []}), allow_empty=True) == []


def test_batchencoding_trajectories_preserve_full_tail_and_resume(tmp_path, monkeypatch):
    import eaimath.model
    prepare = script("139_prepare_round35")

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {"tokenize": True, "add_generation_prompt": True}
            # Real Transformers class: isinstance(BatchEncoding, dict) is false.
            return BatchEncoding({"input_ids": [11, 12], "attention_mask": [1, 1]})

        def __call__(self, text, **kwargs):
            assert kwargs == {"add_special_tokens": False}
            return BatchEncoding({"input_ids": [21] * int(text or 0)})

    monkeypatch.setattr(eaimath.model, "load_tokenizer", lambda *_: Tokenizer())
    out = tmp_path / "r35"
    prepare.write_rows(out / "gold.jsonl", [
        {"example_id": "train", "problem": "one", "completion": "12", "metadata": {"split": "train"}},
        {"example_id": "val", "problem": "two", "completion": "7", "metadata": {"split": "validation"}},
    ])
    generations = tmp_path / "generations.jsonl"
    prepare.write_rows(generations, [
        {"example_id": "train", "response": "32768", "correct": False},
        {"example_id": "val", "response": "", "correct": True},
    ])
    original_generations = sha256(generations)
    prepare.trajectories(out, generations)
    payload = torch.load(out / "trajectories.pt", weights_only=False)
    records, report = payload["records"], payload["report"]
    assert len(records) == 3
    long = records[1]
    assert long["input_ids"].tolist() == [11, 12] + [21] * 32768
    assert long["input_ids"].dtype == torch.int32
    assert long["positions"] == [2, 16386, 32769]
    assert report["positions_after_24k"] == 1
    assert report["failed_train_rollouts"] == 1 and report["failed_validation_rollouts"] == 0
    assert report["excluded"] == [{"id": "val", "origin": "student", "tokens": 0}]
    assert report["train_ids"] == ["train"] and report["validation_ids"] == ["val"]
    hashes = {p: sha256(out / p) for p in ("gold.jsonl", "trajectories.pt", "trajectories.json")}
    prepare.trajectories(out, generations)
    assert {p: sha256(out / p) for p in hashes} == hashes
    assert sha256(generations) == original_generations


@pytest.mark.parametrize("fail", [False, True])
def test_cpu_kernel_override_is_scoped_and_restored(monkeypatch, fail):
    smoke = script("145_smoke_round35")
    fake = ModuleType("transformers.models.qwen3_5.modeling_qwen3_5")
    names = ("FusedRMSNormGated", "causal_conv1d_fn", "causal_conv1d_update",
             "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule")
    def gpu_only(*_args, **_kwargs):
        raise AssertionError("CPU test must not invoke the optional GPU kernel")
    for name in names:
        setattr(fake, name, gpu_only)
    fake.is_fast_path_available = True
    parent = ModuleType("transformers.models.qwen3_5")
    parent.modeling_qwen3_5 = fake
    monkeypatch.setitem(sys.modules, parent.__name__, parent)
    try:
        with smoke.cpu_qwen35_kernels():
            assert all(getattr(fake, name) is None for name in names)
            assert not fake.is_fast_path_available
            if fail:
                raise RuntimeError("deliberate smoke failure")
    except RuntimeError as exc:
        assert fail and str(exc) == "deliberate smoke failure"
    assert all(getattr(fake, name) is gpu_only for name in names)
    assert fake.is_fast_path_available is True


def test_completed_rollouts_are_verified_not_regenerated(tmp_path, monkeypatch):
    runner = script("144_run_round35")
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(runner, "STATE", tmp_path / "state")
    monkeypatch.setattr(runner, "EVIDENCE", tmp_path / "evidence")
    r = runner.Runner(SimpleNamespace(gpus="2,3", traces=Path("unused")))
    snapshot = tmp_path / "rollout.jsonl"
    snapshot.write_text(json.dumps({"example_id": "a"}) + "\n")
    output = runner.EVIDENCE / "r34_rollouts"
    output.mkdir()
    (output / "generations.jsonl").write_text(json.dumps({"example_id": "a", "correct": True}))
    config = {"backend": "vllm", "temperature": 0, "repetition_penalty": 1.2, "seed": 3401,
              "max_new_tokens": 32768, "stop_token_ids": [248044, 248046],
              "vllm_enforce_eager": False, "examples_sha256": sha256(snapshot)}
    (output / "summary.json").write_text(json.dumps({"config": config, "overall": {"num_examples": 1, "accuracy": 1.}}))
    before = {p: sha256(p) for p in output.iterdir()}
    def unexpected(*_args, **_kwargs):
        pytest.fail("completed rollouts must not launch restore or GPU generation")
    monkeypatch.setattr(r, "restore", unexpected)
    monkeypatch.setattr(r, "run", unexpected)
    r.evaluate("r34", "rollouts", snapshot, 1, key="rollouts")
    assert {p: sha256(p) for p in output.iterdir()} == before
    assert next(t for t in r.state["tasks"] if t["key"] == "rollouts")["status"] == "done"


@pytest.mark.parametrize("failed_iters", [None, "0", "2"])
def test_check_only_does_not_bypass_smokes(tmp_path, failed_iters):
    """Exercise the real setup shell without packages, weights, pip or a GPU."""
    wrapper = tmp_path / "fake-python"
    trace = tmp_path / "commands.jsonl"
    wrapper.write_text(f"#!{sys.executable}\n" +
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['R35_TEST_COMMANDS'], 'a') as f: f.write(json.dumps(args)+'\\n')\n"
        "if args[0] == '-c': raise SystemExit(1)  # no developer pytest in fake runtime\n"
        "if args[0].endswith('145_smoke_round35.py'):\n"
        "    if args[args.index('--iters')+1] == os.environ.get('R35_TEST_FAIL_ITERS'): raise SystemExit(7)\n")
    wrapper.chmod(0o755)
    env = {**os.environ, "ROUND35_PYTHON": str(wrapper), "R35_TEST_COMMANDS": str(trace),
           "R35_TEST_FAIL_ITERS": failed_iters or ""}
    result = subprocess.run(["bash", "scripts/setup_round35.sh", "--check-only"],
                            cwd=REPO, env=env, capture_output=True, text=True)
    commands = [json.loads(line) for line in trace.read_text().splitlines()]
    smokes = [cmd for cmd in commands if cmd[0].endswith("145_smoke_round35.py")]
    assert [cmd[cmd.index("--iters")+1] for cmd in smokes] == (["0"] if failed_iters == "0" else ["0", "2"])
    assert "--tokenizer" in smokes[0]
    assert not any("pip" in cmd for cmd in commands), "check-only must never install packages"
    assert result.returncode == (7 if failed_iters else 0)
    assert ("Round 35 setup passed" in result.stdout) == (failed_iters is None)
