from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_round33_manifest_runner_and_gpu_contract() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r33_outcome_preference/progress-manifest.json").read_text()
    )
    keys = [row["key"] for row in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 89
    runner = (ROOT / "scripts/run_round33.sh").read_text()
    assert 'GPU_MEMORY_UTILIZATION="${ROUND33_GPU_MEMORY_UTILIZATION:-0.92}"' in runner
    assert "VLLM_ENABLE_V1_MULTIPROCESSING=0" in runner
    assert "--max-new-tokens 8192" not in runner
    assert "preference_rollout_a" in runner and "preference_rollout_b" in runner
    assert "65536" in runner
    for candidate in load_script("130_select_round33.py").CANDIDATES:
        assert candidate in runner


def test_simpo_orientation_boundary_and_loop_targeting() -> None:
    trainer = load_script("128_train_round33_preference.py")
    good = trainer.simpo_loss(torch.tensor(-1.0), torch.tensor(-3.0), 2.0, 1.0)
    bad = trainer.simpo_loss(torch.tensor(-3.0), torch.tensor(-1.0), 2.0, 1.0)
    assert good < bad
    assert trainer.score_offsets(20, "boundary", 3, 4) == [0, 1, 2, 16, 17, 18, 19]
    assert trainer.score_offsets(5, "boundary", 3, 4) == list(range(5))
    assert trainer.repeated_positions([1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6]) == {11}


def test_replay_comparison_separates_response_and_correctness_drift() -> None:
    compare = load_script("129_compare_round33_replay.py")
    left = {
        "a": {"response": "same", "correct": True, "num_generated_tokens": 2},
        "b": {"response": "left", "correct": False, "num_generated_tokens": 8},
    }
    right = {
        "a": {"response": "same", "correct": True, "num_generated_tokens": 2},
        "b": {"response": "right", "correct": True, "num_generated_tokens": 4},
    }
    row = compare.compare(left, right, "test")
    assert row["exact_response_matches"] == 1
    assert row["correctness_flips"] == 1
    assert row["right_only_correct"] == 1
    assert row["mean_absolute_token_delta"] == 2


def test_preference_builder_deduplicates_but_preserves_stable_failure(tmp_path, monkeypatch) -> None:
    builder = load_script("127_prepare_round33_preferences.py")
    problem = "Find x."
    digest = hashlib.sha256(problem.encode()).hexdigest()
    traces = tmp_path / "traces.jsonl"
    snapshot = tmp_path / "snapshot.jsonl"
    generation_a = tmp_path / "a.jsonl"
    generation_b = tmp_path / "b.jsonl"
    pairs = tmp_path / "pairs.jsonl"
    anchors = tmp_path / "anchors.jsonl"
    report = tmp_path / "report.json"
    traces.write_text(json.dumps({"problem": problem, "answer": "1", "completion": "Correct. \\boxed{1}"}) + "\n")
    snapshot.write_text(json.dumps({
        "example_id": "one", "problem": problem, "answer": "1",
        "metadata": {"problem_sha256": digest},
    }) + "\n")
    rejected = {"example_id": "one", "correct": False, "finished": False, "response": "repeat " * 100, "num_generated_tokens": 100}
    generation_a.write_text(json.dumps(rejected) + "\n")
    generation_b.write_text(json.dumps(rejected) + "\n")
    monkeypatch.setattr(builder, "arguments", lambda: SimpleNamespace(
        traces=traces, snapshot=snapshot, generations=[generation_a, generation_b],
        pairs=pairs, anchors=anchors, report=report,
    ))
    builder.main()
    pair_rows = [json.loads(line) for line in pairs.open()]
    frozen = json.loads(report.read_text())
    assert len(pair_rows) == 1 and pair_rows[0]["stable_failure"] is True
    assert frozen["stable_failure_problems"] == 1
    assert frozen["categories"]["duplicate_rejected"] == 1


def test_vllm_diagnostic_controls_are_exposed_and_recorded() -> None:
    cli = (ROOT / "scripts/02_baseline_eval.py").read_text()
    backend = (ROOT / "src/eaimath/vllm_backend.py").read_text()
    evaluate = (ROOT / "src/eaimath/evaluate.py").read_text()
    for flag in ("--vllm-enforce-eager", "--vllm-max-num-seqs"):
        assert flag in cli
    assert "enforce_eager" in backend and "max_num_seqs" in backend
    assert "enforce_eager" in evaluate and "max_num_seqs" in evaluate


def test_round33_design_is_outcome_grounded_and_leakage_free() -> None:
    design = (ROOT / "experiments/rounds/r33_outcome_preference/ROUND.md").read_text()
    for paper in ("2305.18290", "2405.14734", "2403.07691", "1908.04319", "2503.14476"):
        assert paper in design
    assert "evaluation prompts never enter training" in design
    assert "All six" in design and "twice at n=100" in design
    assert "not faithful reproductions" in design
