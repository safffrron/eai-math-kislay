from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
ROUND = ROOT / "experiments/rounds/r34_resolved_precision"


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_denominator_and_historical_defaults(tmp_path):
    denominator = script("133_audit_round34_denominator.py")
    assert denominator.ceiling(20) == 1_863_965_619
    assert denominator.ceiling(40) == 3_727_931_238
    assert denominator.ceiling(10) == 931_982_809
    with pytest.raises(ValueError):
        denominator.ceiling(0)
    out = tmp_path / "audit.json"
    subprocess.run([
        sys.executable, str(ROOT / "scripts/133_audit_round34_denominator.py"),
        "--out", str(out),
    ], cwd=ROOT, check=True, capture_output=True)
    assert json.loads(out.read_text())["resolved_hf_weight_file_bytes"] == 9_319_828_096
    from eaimath.buckets import BY_NAME
    assert int(BY_NAME["B"].high_gb * 1e9) == 1_682_400_000
    for name in ("14_pack_submission.py", "17_validate_artifact.py"):
        text = (ROOT / "scripts" / name).read_text()
        assert 'else int(BY_NAME["B"].high_gb * 1e9)' in text


def test_progress_manifest_matches_runner_and_candidate_registry():
    selector = script("134_select_round34.py")
    collector = script("135_collect_round34.py")
    assert selector.CANDIDATES == collector.CANDIDATES
    tasks = json.loads((ROUND / "progress-manifest.json").read_text())["tasks"]
    keys = {row["key"] for row in tasks}
    assert len(tasks) == len(keys) == 60
    expected = {
        "preflight", "denominator", "restore_r13", "fisher", "plans", "n100_r13",
        "select_n100", "n560_r13", "select_n560", "term65_r13", "collect", "cleanup",
    }
    for candidate in selector.CANDIDATES:
        expected.update(f"{phase}_{candidate}" for phase in (
            "build", "restore", "n30", "n100", "n560", "term65",
        ))
    assert keys == expected
    runner = (ROOT / "scripts/run_round34.sh").read_text()
    assert "export VLLM_ENABLE_V1_MULTIPROCESSING=0" in runner
    assert "--vllm-enforce-eager" not in runner
    assert "ROUND34_GPU_MEMORY_UTILIZATION:-0.92" in runner
    assert "--max-new-tokens \"$tokens\"" in runner
    assert "CEILING=1863965619" in runner
    assert "unset CUDA_VISIBLE_DEVICES" in runner
    assert "--ceiling-bytes \"$CEILING\"" in runner
    assert "136_validate_round34_layout.py" in runner
    assert 'if [[ ! -f "$ROOT/plans/$stem.json" ]]' in runner
    assert '--datasets "$suite"' in runner
    assert "--datasets signal" not in runner
    specs = re.findall(r"^  '([^']+\|m\d+l\d+a\d+e\d+\|[^']+)'$", runner, re.M)
    assert {row.split("|")[0] for row in specs} == set(selector.CANDIDATES)
    subprocess.run(["bash", "-n", str(ROOT / "scripts/run_round34.sh")], check=True)


def test_eval_verification_rejects_wrong_ids_and_summary(tmp_path):
    runtime = script("137_round34_runtime.py")
    snapshot = tmp_path / "snapshot.jsonl"
    snapshot.write_text('\n'.join(json.dumps({"example_id": key}) for key in ("a", "b")))
    run = tmp_path / "run"
    run.mkdir()
    rows = [{"example_id": "b", "correct": False}, {"example_id": "a", "correct": True}]
    (run / "generations.jsonl").write_text('\n'.join(map(json.dumps, rows)))
    (run / "summary.json").write_text(json.dumps({"overall": {"num_examples": 2, "accuracy": .5}}))
    assert runtime.verify_eval(run, snapshot, 2)["verified"]
    (run / "summary.json").write_text(json.dumps({"overall": {"num_examples": 2, "accuracy": 1}}))
    with pytest.raises(ValueError, match="accuracy"):
        runtime.verify_eval(run, snapshot, 2)
    rows[1]["example_id"] = "b"
    (run / "generations.jsonl").write_text('\n'.join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="duplicate"):
        runtime.verify_eval(run, snapshot, 2)


def test_bounded_cleanup_preserves_artifacts_and_rejects_symlinks(tmp_path):
    runtime = script("137_round34_runtime.py")
    root = tmp_path / "checkpoints/r34"
    source = root / "sources/candidate"
    source.mkdir(parents=True)
    (source / "test.txt").write_text("reproducible")
    runtime.prune(source, root)
    assert not source.exists()
    for forbidden in (root, root.parent, root / "artifacts", tmp_path):
        with pytest.raises(ValueError):
            runtime.prune(forbidden, root)
    with pytest.raises(ValueError, match="parent traversal"):
        runtime.prune(root / "sources/../artifacts", root)
    outside = tmp_path / "kept"
    outside.mkdir()
    link = root / "sources/link"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        runtime.prune(link, root)
    assert outside.is_dir()


def test_selection_demands_complete_required_evidence(tmp_path):
    selector = script("134_select_round34.py")
    for name in ("r13", *selector.CANDIDATES):
        run = tmp_path / f"b_{name}_n100"
        run.mkdir()
        (run / "summary.json").write_text(json.dumps({"overall": {
            "num_examples": 100, "accuracy": .9, "parse_rate": .96,
            "truncation_rate": .04, "mean_generated_tokens": 8000,
        }}))
    command = [sys.executable, str(ROOT / "scripts/134_select_round34.py"),
               "--round-dir", str(tmp_path), "--tier", "n100", "--out", str(tmp_path / "selection.json")]
    subprocess.run(command, check=True, capture_output=True)
    assert len(json.loads((tmp_path / "selection.json").read_text())["selected"]) == 4
    (tmp_path / "b_attn10_n100/summary.json").unlink()
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert "missing required" in result.stderr
    physical = tmp_path / "physical"
    physical.mkdir()
    (physical / "attn10-size-rejected.json").write_text('{}')
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert "frozen selection changed" in result.stderr
    (tmp_path / "selection.json").unlink()
    subprocess.run(command, check=True, capture_output=True)


def test_fixed_vocabulary_retains_incumbent_ids(tmp_path):
    from collections import Counter
    from types import SimpleNamespace
    packer = script("14_pack_submission.py")
    tokenizer = SimpleNamespace(get_vocab=lambda: {str(i): i for i in range(5)}, all_special_ids=[4])
    path = tmp_path / "keep.json"
    path.write_text('[4, 1, 0]')
    result = packer.frozen_keep_set(path, Counter({0: 2, 1: 1, 2: 1}), tokenizer, 3)
    assert result["keep_ids"] == [4, 1, 0]
    assert result["token_coverage"] == .75
    assert result["frozen_keep_sha256"]
    path.write_text('[1, 0, 0]')
    with pytest.raises(ValueError, match="duplicate"):
        packer.frozen_keep_set(path, Counter(), tokenizer, 3)
    path.write_text('[1, 0, 2]')
    with pytest.raises(ValueError, match="special"):
        packer.frozen_keep_set(path, Counter(), tokenizer, 3)


def test_round33_one_pair_failure_cannot_silently_recur():
    trainer = script("128_train_round33_preference.py")
    rows = [{"example_id": str(index)} for index in range(33)]
    held = trainer.split_example_ids(rows, 48, 3400)
    with pytest.raises(ValueError, match="1 train / 32 validation"):
        trainer.audit_population(rows, held)
    audit = trainer.audit_population(rows, held, allow_historical=True)
    assert audit["training_examples"] == 1
    large = [{"example_id": str(index)} for index in range(100)]
    assert trainer.audit_population(large, set(map(str, range(20))))["training_examples"] == 80


def test_pairing_rejects_different_populations(tmp_path, monkeypatch):
    collector = script("135_collect_round34.py")
    monkeypatch.setattr(collector, "ROOT", tmp_path)
    for name, key in (("r13", "a"), ("new", "b")):
        path = tmp_path / f"b_{name}_n560"
        path.mkdir()
        (path / "generations.jsonl").write_text(json.dumps({"example_id": key, "correct": True}))
    with pytest.raises(ValueError, match="paired IDs differ"):
        collector.paired("r13", "new", "n560")
    assert collector.exact_mcnemar(0, 0) == 1
    assert collector.exact_mcnemar(0, 5) == .0625
