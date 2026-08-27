from __future__ import annotations

import importlib.util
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


def test_round32_manifest_and_runner_contract() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r32_reliability_opd/progress-manifest.json").read_text()
    )
    keys = [row["key"] for row in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 91
    runner = (ROOT / "scripts/run_round32.sh").read_text()
    assert 'GPU_MEMORY_UTILIZATION="${ROUND32_GPU_MEMORY_UTILIZATION:-0.92}"' in runner
    assert "--num-problems 685 --seed 3201" in runner
    assert "--max-new-tokens 8192 --temperature 1" in runner
    assert "65536" in runner
    for candidate in load_script("124_select_round32.py").CANDIDATES:
        assert candidate in runner


def test_reliability_weights_have_declared_orientation() -> None:
    trainer = load_script("120_train_round31_onpolicy.py")
    student_log = torch.log_softmax(torch.tensor([
        [3.0, 1.0, 0.0], [2.0, 1.0, 0.0], [1.0, 1.0, 1.0]
    ]), dim=-1)
    labels = torch.tensor([0, 0, 0])
    record = {
        "teacher_label_logprob": torch.tensor([-0.1, -0.5, -1.5]),
        "teacher_entropy": torch.tensor([0.2, 0.8, 1.0]),
    }
    uniform = trainer.reliability_weights("uniform", record, student_log, labels, 0.5)
    early = trainer.reliability_weights("iw_prefix", record, student_log, labels, 0.5)
    late = trainer.reliability_weights("late_position", record, student_log, labels, 0.5)
    fire = trainer.reliability_weights("fire_entropy", record, student_log, labels, 0.5)
    assert torch.allclose(uniform, torch.ones(3))
    assert early[0] > early[-1]
    assert late[0] < late[-1]
    assert abs(float(fire.mean()) - 1.0) < 1e-6
    assert torch.isfinite(fire).all()


def test_rescue_mixture_changes_only_failed_student_with_correct_teacher(
    tmp_path, monkeypatch,
) -> None:
    rescue = load_script("123_build_round32_rescue.py")
    student = tmp_path / "student.jsonl"
    teacher = tmp_path / "teacher.jsonl"
    out = tmp_path / "mixture.jsonl"
    report = tmp_path / "report.json"
    rows_student = [
        {"example_id": "a", "correct": True, "response": "student-a"},
        {"example_id": "b", "correct": False, "response": "student-b"},
        {"example_id": "c", "correct": False, "response": "student-c"},
    ]
    rows_teacher = [
        {"example_id": "a", "correct": True, "response": "teacher-a"},
        {"example_id": "b", "correct": True, "response": "teacher-b"},
        {"example_id": "c", "correct": False, "response": "teacher-c"},
    ]
    student.write_text("".join(json.dumps(row) + "\n" for row in rows_student))
    teacher.write_text("".join(json.dumps(row) + "\n" for row in rows_teacher))
    monkeypatch.setattr(
        rescue, "arguments",
        lambda: SimpleNamespace(student=student, teacher=teacher, out=out, report=report),
    )
    rescue.main()
    mixed = {row["example_id"]: row for row in map(json.loads, out.open())}
    frozen = json.loads(report.read_text())
    assert mixed["a"]["response"] == "student-a"
    assert mixed["b"]["response"] == "teacher-b"
    assert mixed["c"]["response"] == "student-c"
    assert frozen["teacher_rescues"] == 1
    assert frozen["unresolved"] == 1


def test_n30_selector_forces_exact_replication(tmp_path, monkeypatch) -> None:
    selector = load_script("124_select_round32.py")
    scores = {
        "rep_identity_384": 0.70,
        "scale_identity_685": 0.90,
        "iw_identity_685": 0.89,
        "late_identity_685": 0.88,
        "fire_identity_685": 0.87,
        "rescue_identity_685": 0.86,
        "refresh_identity_685": 0.85,
        "r13": 0.80,
        "r31_identity": 0.82,
    }
    for name, accuracy in scores.items():
        run = tmp_path / f"b_{name}_n30"
        run.mkdir()
        (run / "summary.json").write_text(json.dumps({"overall": {
            "num_examples": 30, "accuracy": accuracy, "parse_rate": 1.0,
            "truncation_rate": 0.0, "mean_generated_tokens": 100.0,
        }}))
    out = tmp_path / "selection.json"
    monkeypatch.setattr(
        selector, "arguments",
        lambda: SimpleNamespace(round_dir=tmp_path, tier="n30", out=out),
    )
    selector.main()
    report = json.loads(out.read_text())
    assert report["selected"][:4] == [
        "scale_identity_685", "iw_identity_685", "late_identity_685",
        "fire_identity_685",
    ]
    assert report["selected"][-1] == "rep_identity_384"


def test_round32_research_contract_names_primary_changed_premises() -> None:
    design = (ROOT / "experiments/rounds/r32_reliability_opd/ROUND.md").read_text()
    for paper in ("2604.13016", "2606.22600", "2605.21606", "2606.02684", "2607.26057", "2608.10905"):
        assert paper in design
    assert "does **not** claim to reproduce either system" in design
    assert "exact replication is forced forward" in design


def test_round32_failure_inspector_taxonomy_and_instability(tmp_path) -> None:
    inspector = load_script("126_inspect_round32_failures.py")
    rows_a = {
        "ok": {"correct": True, "finished": True, "predicted": "1", "response": "done", "num_generated_tokens": 2},
        "trunc": {"correct": False, "finished": False, "predicted": None, "response": "loop " * 50, "num_generated_tokens": 100},
        "wrong": {"correct": False, "finished": True, "predicted": "2", "response": "answer 2", "num_generated_tokens": 4},
    }
    rows_b = {
        "ok": dict(rows_a["ok"]),
        "trunc": {"correct": True, "finished": True, "predicted": "3", "response": "fixed", "num_generated_tokens": 3},
        "wrong": dict(rows_a["wrong"]),
    }
    summary = inspector.summarize(rows_a)
    assert summary["categories"] == {
        "correct": 1, "truncated_unparsed": 1, "finished_wrong": 1,
    }
    unstable = inspector.instability(rows_a, rows_b)
    assert unstable["correctness_flips"] == 1
    assert unstable["right_only"] == 1
    paired = inspector.paired(rows_a, rows_b)
    assert paired["right_only_ids"] == ["trunc"]
    assert paired["both_wrong_ids"] == ["wrong"]
    chosen = inspector.representative_failures(["trunc", "wrong"], {"a": rows_a}, 2)
    assert set(chosen) == {"trunc", "wrong"}
    assert inspector.tail_repeat_ratio("+10" * 100) > 0.9


def test_round32_frozen_evidence_closes_prefix_reliability_without_frontier() -> None:
    archive = json.loads(
        (ROOT / "experiments/rounds/r32_reliability_opd/archived-summary.json").read_text()
    )
    assert archive["completed_stages"] == archive["total_stages"] == 91
    rows = archive["generation"]["n560"]
    assert rows["r13"]["pooled_correct"] == 966
    assert rows["r31_identity"]["pooled_correct"] == 972
    assert rows["rep_identity_384"]["pooled_correct"] == 972
    assert rows["scale_identity_685"]["pooled_correct"] == 970
    paired = archive["paired_evidence"]
    assert paired["rep_vs_r13_n560"]["mcnemar_exact_p"] == 0.6368
    assert paired["rep_vs_r31_n560"]["r31_only"] == paired["rep_vs_r31_n560"]["rep_only"] == 53
    assert archive["decision"]["matched_checkpoint_frontier_moved"] is False
    failures = archive["raw_failure_analysis"]
    assert failures["stable_checkpoint_failures"] == 23
    assert failures["stable_termination_failures"] == 21
    assert failures["replicate_instability"]["rep_identity_384"]["correctness_flips"] == 62
    checkpoint = (ROOT / "docs/checkpoints/CHECKPOINT-14.md").read_text()
    assert "3,072" in checkpoint
    assert "temperature 1" in checkpoint
    assert "failure-analysis.md" in checkpoint
