"""Numerical, physical, leakage and real-orchestrator regression tests for R35."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from eaimath.frontier35 import (RESIDUAL_ARMS, exact_rounding_entry, positions, problem_key,
                                peft_merged_weight, reduced_rank_ridge, residual_targets, sha256, tree_hash,
                                unpadded_hybrid_quantization_hooks)

REPO = Path(__file__).resolve().parents[1]


def script(stem):
    spec = importlib.util.spec_from_file_location(stem, REPO / "scripts" / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ridge_matches_full_rank_closed_form():
    torch.manual_seed(7)
    x = torch.randn(25, 8)
    y = torch.randn(25, 6)
    weights = torch.rand(25)+.1
    b, a = reduced_rank_ridge(x, y, 6, weights, ridge=.03)
    xw, yw = x*weights.sqrt()[:, None], y*weights.sqrt()[:, None]
    lam = float((xw@xw.T).diagonal().mean())*.03
    expected = torch.linalg.solve(xw.T@xw+lam*torch.eye(8), xw.T@yw).T
    assert torch.allclose(b@a, expected, atol=3e-5, rtol=3e-5)


def test_low_rank_ridge_beats_zero_and_is_rank_bounded():
    torch.manual_seed(8)
    x = torch.randn(20, 10)
    y = x @ torch.randn(10, 2) @ torch.randn(2, 12)
    b, a = reduced_rank_ridge(x, y, 2, ridge=.001)
    assert (x@(b@a).T-y).square().mean() < y.square().mean()*.001
    assert torch.linalg.matrix_rank(b@a).item() == 2


def test_degenerate_regression_is_finite_zero():
    for x, y in ((torch.zeros(10, 4), torch.randn(10, 5)), (torch.randn(10, 4), torch.zeros(10, 5))):
        b, a = reduced_rank_ridge(x, y, 8)
        assert b.shape == (5, 8) and a.shape == (8, 4)
        assert not (b@a).any()


def test_guard_and_tail_are_real_target_ablation():
    x = torch.eye(3)
    teacher, student = torch.ones(3, 2), torch.zeros(3, 2)
    delta = torch.full((2, 3), 2.)
    tail, anchor = torch.tensor([False, False, True]), torch.tensor([True, False, True])
    outputs = {k: residual_targets(k, x, teacher, student, delta, tail, anchor) for k in RESIDUAL_ARMS}
    assert torch.equal(outputs["local_r16"][0], torch.full((3, 2), 2.))
    assert torch.equal(outputs["paired_r16"][0], teacher)
    assert outputs["tail_r16"][1].tolist() == [1, 1, 4]
    assert outputs["guard_r16"][1].tolist() == [4, 1, 16]
    assert not outputs["guard_r16"][0][anchor].any()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_exact_learned_grid_roundtrip(dtype):
    from eaimath.artifact import unpack_gptq_entry
    torch.manual_seed(1)
    scale = (torch.rand(6, 4)*.1+.01).to(dtype)
    scale[::2] *= -1  # Official full-range AutoRound grids can have signed scales.
    codes = torch.randint(0, 16, (6, 4, 8))
    weight = (scale[:, :, None]*(codes-8).to(dtype)).reshape(6, 32).bfloat16()
    entry = exact_rounding_entry(weight, scale, 8, group=8)
    assert torch.equal(unpack_gptq_entry(entry), weight)


def test_off_grid_and_invalid_scale_rejected():
    with pytest.raises(ValueError):
        exact_rounding_entry(torch.ones(2, 8)*.13, torch.ones(2, 1)*.1, 8, group=8)
    with pytest.raises(ValueError):
        exact_rounding_entry(torch.ones(2, 8), torch.zeros(2, 1), 8, group=8)


def test_hybrid_mask_preserves_padding_and_causality():
    class Attention(torch.nn.Module):
        def forward(self, hidden_states, attention_mask=None, **kwargs):
            return attention_mask
    model = torch.nn.Module()
    model.block = torch.nn.Module()
    model.block.self_attn = Attention()
    handles = unpadded_hybrid_quantization_hooks(model)
    hidden = torch.ones(2, 4, 8)
    binary = torch.tensor([[1, 1, 1, 0], [0, 1, 1, 0]], dtype=torch.float32)
    actual = model.block.self_attn(hidden, attention_mask=binary)
    expected = torch.ones(4, 4).tril().bool()[None, None] & binary[:, None, None, :].bool()
    assert actual.dtype == torch.bool and torch.equal(actual, expected)
    assert not actual[..., -1].any(), "AutoRound's final masked key must not be discarded"
    assert model.block.self_attn(hidden, attention_mask=actual) is actual
    assert model.block.self_attn(hidden, attention_mask=None) is None
    with pytest.raises(ValueError):
        model.block.self_attn(hidden, attention_mask=binary*.5)
    with pytest.raises(ValueError):
        model.block.self_attn(hidden, attention_mask=binary, past_key_values=object())
    for handle in handles:
        handle.remove()


def test_hash_tracks_tensor_dtype_bytes_and_shape():
    x = {"x": torch.tensor([1, 2], dtype=torch.bfloat16)}
    assert tree_hash(x) == tree_hash({"x": x["x"].clone()})
    assert tree_hash(x) != tree_hash({"x": x["x"].float()})


def test_true_tail_is_not_prefix_truncated():
    selected = positions(200, 32768)
    assert selected == [200, 16584, 32967]
    assert problem_key(r"x \left( y \right)") == problem_key("x(y)")


def test_full_context_chunk_forward_matches_full():
    capture = script("141_capture_round35")
    class FakeModel:
        def __call__(self, input_ids, attention_mask, use_cache, logits_to_keep, past_key_values=None):
            from types import SimpleNamespace
            prior = past_key_values or 0
            total = prior + int(input_ids.sum())
            assert attention_mask.shape[1] >= input_ids.shape[1]
            return SimpleNamespace(logits=torch.tensor([[[float(total)]]]), past_key_values=total if use_cache else None)
    ids = torch.arange(1600)
    assert torch.equal(capture.forward(FakeModel(), ids, "cpu", True), capture.forward(FakeModel(), ids, "cpu", False))


def test_snapshot_cannot_be_silently_overwritten(tmp_path):
    prepare = script("139_prepare_round35")
    path = tmp_path / "test.jsonl"
    prepare.write_rows(path, [{"a": 1}])
    prepare.write_rows(path, [{"a": 1}])
    with pytest.raises(ValueError):
        prepare.write_rows(path, [{"a": 2}])


def test_training_and_confirmation_are_problem_disjoint(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import sys
    prepare = script("139_prepare_round35")
    monkeypatch.chdir(tmp_path)
    reset = tmp_path / "data/r27_reset"
    reset.mkdir(parents=True)
    prepare.write_rows(reset / "checkpoint.jsonl", [{"problem":"already evaluated"}])
    traces = tmp_path / "traces.jsonl"
    prepare.write_rows(traces, [{"problem":f"train {i}","answer":"1","completion":r"\boxed{1}"} for i in range(400)] +
                       [{"problem":"already evaluated","answer":"1","completion":r"\boxed{1}"},
                        {"problem":"bad trace","answer":"1","completion":r"\boxed{2}","correct":False}])
    def fake_dataset(model_id, subject, split, revision):
        assert model_id == "EleutherAI/hendrycks_math" and split == "test"
        assert revision == prepare.DATA_REVISION
        problems = ["already evaluated", "train 0", "bad trace"]+[f"fresh {subject} {i}" for i in range(55)]
        return [{"problem":p,"solution":r"\boxed{1}"} for p in problems]
    monkeypatch.setitem(sys.modules,"datasets",SimpleNamespace(load_dataset=fake_dataset))
    out = tmp_path / "r35"
    prepare.prepare(traces, out)
    gold = prepare.jsonl(out / "gold.jsonl")
    confirm = prepare.jsonl(out / "confirmation.jsonl")
    assert len(gold) == 384 and sum(r["metadata"]["split"] == "validation" for r in gold) == 64
    assert all(r["problem"].startswith("train ") for r in gold)
    assert len(confirm) == 280 and all(r["problem"].startswith("fresh ") for r in confirm)
    before = sha256(out / "snapshots.json")
    prepare.prepare(traces, out)
    assert sha256(out / "snapshots.json") == before


def test_physical_merge_rounds_delta_before_adding():
    torch.manual_seed(3501)
    base = torch.randn(8, 10).bfloat16()
    a, b = torch.randn(3, 10).bfloat16(), torch.randn(8, 3).bfloat16()
    expected = base.clone()
    expected += (b.float() @ a.float()).to(base.dtype)
    assert torch.equal(peft_merged_weight(base, a, b), expected)


def test_paired_count_not_mistaken_for_id_list():
    collect = script("143_collect_round35")
    old = {"a": {"correct": True}, "b": {"correct": False}}
    new = {"a": {"correct": False}, "b": {"correct": True}}
    result = collect.paired(old, new)
    assert result["shared"] == 2 and result["gained"] == ["b"] and result["lost"] == ["a"]
    assert result["exact_mcnemar_p"] == 1


def test_progress_keys_unique_and_safe_cleanup(tmp_path, monkeypatch):
    from types import SimpleNamespace
    runner = script("144_run_round35")
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(runner, "STATE", tmp_path / "state")
    monkeypatch.setattr(runner, "EVIDENCE", tmp_path / "evidence")
    args = SimpleNamespace(gpus="2,3", traces=Path("data/traces.jsonl"))
    r = runner.Runner(args)
    keys = [task["key"] for task in r.state["tasks"]]
    assert len(keys) == len(set(keys))
    assert len(keys) == 56
    with pytest.raises(ValueError):
        runner.discard(Path("checkpoints/r34"))
    with pytest.raises(ValueError):
        runner.discard(Path("checkpoints/r35"))


def test_verify_requires_contract_and_exact_raw_ids(tmp_path):
    collect = script("143_collect_round35")
    snapshot = tmp_path / "snapshot.jsonl"
    snapshot.write_text(json.dumps({"example_id": "a"})+"\n")
    directory = tmp_path / "r34_n100"
    directory.mkdir()
    (directory / "generations.jsonl").write_text(json.dumps({"example_id": "a", "correct": True}))
    config = {"backend":"vllm", "temperature":0, "repetition_penalty":1.2, "seed":3401,
              "max_new_tokens":32768, "stop_token_ids":[248044,248046], "vllm_enforce_eager":False,
              "examples_sha256":sha256(snapshot)}
    summary = {"config":config, "overall":{"num_examples":1,"accuracy":1.}}
    (directory / "summary.json").write_text(json.dumps(summary))
    assert collect.verify(tmp_path,"r34","n100",snapshot,1)["accuracy"] == 1
    config["max_new_tokens"] = 65536
    (directory / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="contract mismatch"):
        collect.verify(tmp_path,"r34","n100",snapshot,1)


def test_pin_and_no_uncontrolled_dependency_upgrade():
    setup = (REPO / "scripts/setup_round35.sh").read_text()
    assert "--no-deps --require-hashes" in setup
    runner = (REPO / "scripts/144_run_round35.py").read_text()
    assert '"--gpu-memory-utilization", ".92"' in runner
    assert '"n560", Path("data/r27_reset/checkpoint.jsonl"), 560' in runner
    assert '"--max-new-tokens", tokens' in runner


def test_real_collector_complete_suite_and_missing_evidence(tmp_path, monkeypatch, capsys):
    collect = script("143_collect_round35")
    monkeypatch.chdir(tmp_path)
    from eaimath.frontier35 import CHALLENGERS, CONTROLS
    root = tmp_path / "round"
    snapshots = {}
    for tier, path, n in (("n100", "data/r27_reset/gate.jsonl", 100),
                          ("n560", "data/r27_reset/checkpoint.jsonl", 560),
                          ("confirmation", "data/r35/confirmation.jsonl", 280),
                          ("term65", "data/r27_reset/termination_dev.jsonl", 60)):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps({"example_id": str(i), "problem": f"problem {i}", "answer": "1"}) for i in range(n)))
        snapshots[tier] = (path, n)
    for index, name in enumerate(CONTROLS+CHALLENGERS):
        (root / "physical").mkdir(parents=True, exist_ok=True)
        (root / "physical" / f"{name}.json").write_text(json.dumps({"status":"READY", "charged_bytes":100, "margin_bytes":50}))
        for tier, (snapshot, n) in snapshots.items():
            out = root / f"{name}_{tier}"
            out.mkdir()
            predictions = [{"example_id":str(i), "correct":(i+index)%9 != 0, "response":f"response {i}",
                            "source":"math", "gold":"1", "finished":True} for i in range(n)]
            (out / "generations.jsonl").write_text("\n".join(map(json.dumps, predictions)))
            config = {"backend":"vllm", "temperature":0, "repetition_penalty":1.2, "seed":3401,
                      "max_new_tokens":65536 if tier == "term65" else 32768,
                      "stop_token_ids":[248044,248046], "vllm_enforce_eager":False, "examples_sha256":sha256(snapshot)}
            summary = {"config":config, "overall":{"num_examples":n,"accuracy":sum(r["correct"] for r in predictions)/n,
                       "parse_rate":1.,"truncation_rate":0.,"mean_generated_tokens":100}}
            (out / "summary.json").write_text(json.dumps(summary))
    Path("data/r35/trajectories.json").write_text(json.dumps({"failed_rollouts":30,"guard_power_warning":False,
                                                           "positions_after_8k":100,"positions_after_24k":20}))
    collect.nominate(root)
    collect.collect(root)
    assert "ROUND 35 COMPLETE" in capsys.readouterr().out
    summary = json.loads((root / "live-summary.json").read_text())
    assert len(summary["candidates"]) == 11
    assert summary["paired"]["v24_e8/n560"]["shared"] == 560
    excerpts = summary["failures"]["v24_e8/n560"]
    assert excerpts and excerpts[0]["problem"].startswith("problem")
    (root / "v24_e8_n560/generations.jsonl").unlink()
    with pytest.raises(ValueError, match="incomplete/wrong"):
        collect.collect(root)


def test_worker_failure_is_not_marked_done(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import sys
    runner = script("144_run_round35")
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(runner, "STATE", tmp_path / "state")
    monkeypatch.setattr(runner, "EVIDENCE", tmp_path / "evidence")
    r = runner.Runner(SimpleNamespace(gpus="2,3", traces=Path("unused")))
    failures = r.run_wave([("build-ar_200", [sys.executable,"-c","raise SystemExit(7)"], "2"),
                           ("build-ar_rtn", [sys.executable,"-c","print('ok')"], "3")], tolerate=True)
    assert failures == ["build-ar_200"]
    states = {t["key"]: t["status"] for t in r.state["tasks"]}
    assert states["build-ar_200"] != "done" and states["build-ar_rtn"] == "done"
    r.run_wave([("build-ar_200", [sys.executable,"-c","print('resumed')"], "2")])
    assert next(t for t in r.state["tasks"] if t["key"] == "build-ar_200")["status"] == "done"
