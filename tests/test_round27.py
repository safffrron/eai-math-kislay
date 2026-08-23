from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from eaimath.data import load_examples_file
from eaimath.model import tokenizer_special_token_metadata
from eaimath.vllm_backend import build_sampling_params


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reset_cleanup_protects_only_exact_frontier_assets() -> None:
    cleanup = load_script("94_cleanup_reset.py")
    retained = set(cleanup.REQUIRED_RETAINED)
    removed = set(cleanup.CHECKPOINT_REMOVE)
    assert not retained & removed
    assert "r14_qwen3.5_short2500" in retained
    assert "r18/artifacts/c_nested_tail.pt" in retained
    assert "r18/adapters/b_postq_jsd_r8" in retained
    assert {"r19", "r20", "r21", "r22", "r23", "r24", "r25", "r26"} <= removed
    assert all("*" not in path and "?" not in path for path in removed)


def test_cleanup_remove_exact_leaves_unknown_sibling(tmp_path: Path) -> None:
    cleanup = load_script("94_cleanup_reset.py")
    reject = tmp_path / "r26"
    reject.mkdir()
    (reject / "large.bin").write_bytes(b"reject")
    unknown = tmp_path / "future"
    unknown.mkdir()
    (unknown / "keep.bin").write_bytes(b"keep")
    cleanup.remove_exact([reject])
    assert not reject.exists()
    assert (unknown / "keep.bin").read_bytes() == b"keep"


def test_cleanup_archive_is_verified_and_resume_safe(tmp_path: Path) -> None:
    cleanup = load_script("94_cleanup_reset.py")
    source = tmp_path / "experiments" / "rounds" / "r26" / "logs"
    source.mkdir(parents=True)
    (source / "runner.log").write_text("complete\n")
    first = cleanup.archive_round(tmp_path, "r26", [source])
    assert not source.exists()
    assert first["files"] == 1

    # A later ignored log under the same archived root can be cleaned only if
    # the existing archive already contains identical evidence. Recreate that
    # exact source to exercise the interrupted-removal resume path.
    source.mkdir(parents=True)
    (source / "runner.log").write_text("complete\n")
    resumed = cleanup.archive_round(tmp_path, "r26", [source])
    assert resumed["resumed_existing_archive"] is True
    assert not source.exists()


def test_snapshot_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "snapshot.jsonl"
    row = {"example_id": "x", "problem": "p", "answer": "1", "source": "s"}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="duplicate example id"):
        load_examples_file(path)


def test_snapshot_loader_preserves_frozen_order_and_limit(tmp_path: Path) -> None:
    path = tmp_path / "snapshot.jsonl"
    rows = [
        {"example_id": f"x{i}", "problem": f"p{i}", "answer": str(i), "source": "s"}
        for i in range(3)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    loaded = load_examples_file(path, limit=2)
    assert [row.example_id for row in loaded] == ["x0", "x1"]


def test_tokenizer_metadata_supports_transformers5_qwen_api() -> None:
    class AddedTokenLike:
        def __str__(self) -> str:
            return "<|extra|>"

    class Qwen2TokenizerLike:
        eos_token = "<|endoftext|>"
        eos_token_id = 248044
        pad_token = "<|endoftext|>"
        pad_token_id = 248044
        all_special_tokens = [AddedTokenLike()]
        all_special_ids = [248044]
        special_tokens_map = {
            "eos_token": AddedTokenLike(),
            "additional_special_tokens": [AddedTokenLike()],
        }
        # Deliberately no additional_special_tokens attribute, matching the
        # Transformers 5 Qwen2Tokenizer seen on Pandu.

    metadata = tokenizer_special_token_metadata(Qwen2TokenizerLike())
    assert metadata["additional_special_tokens"] == ["<|extra|>"]
    assert metadata["special_tokens_map"]["eos_token"] == "<|extra|>"
    json.dumps(metadata)


def test_vllm_contract_passes_request_seed_and_restrictions(monkeypatch) -> None:
    class FakeSamplingParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "vllm",
        types.SimpleNamespace(SamplingParams=FakeSamplingParams),
    )
    params = build_sampling_params(
        max_new_tokens=65536,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        presence_penalty=1.5,
        repetition_penalty=1.0,
        seed=2701,
        allowed_token_ids=[1, 248044, 248046],
        stop_token_ids=[248046, 248044, 248046],
    )
    assert params.seed == 2701
    assert params.stop_token_ids == [248044, 248046]
    assert params.allowed_token_ids == [1, 248044, 248046]
    assert params.max_tokens == 65536


def test_reset_comparator_detects_exact_and_behavioral_changes() -> None:
    comparator = load_script("96_compare_reset_runs.py")
    row = {
        "example_id": "x", "response": "a", "predicted": "1", "correct": True,
        "finished": True, "think_closed": True, "num_generated_tokens": 2,
        "num_prompt_tokens": 3, "gold": "1", "source": "s",
    }
    exact = comparator.compare({"x": row}, {"x": dict(row)}, "exact")
    assert exact["exact_match"] is True
    changed_row = {**row, "response": "b", "finished": False, "correct": False}
    changed = comparator.compare({"x": row}, {"x": changed_row}, "changed")
    assert changed["exact_match"] is False
    assert changed["changed_fields"]["response"] == 1
    assert changed["paired_correctness"] == {"left_only": 1, "right_only": 0}


def test_collector_reports_only_latest_real_diagnostics(tmp_path: Path) -> None:
    collector = load_script("97_collect_round27.py")
    log = tmp_path / "runner.log"
    log.write_text(
        "===== Round 27 invocation old =====\n"
        "Traceback (most recent call last):\n"
        "ERROR: old failure\n"
        "===== Round 27 invocation new =====\n"
        '"max_abs_repack_error": 0.01\n'
        "ROUND 27 COMPLETE\n"
    )
    assert collector.diagnostic_matches(log) == []


def test_round27_manifest_and_runner_are_a_reset_not_a_search() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r27_measurement_reset/progress-manifest.json").read_text()
    )
    keys = [task["key"] for task in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 34
    assert keys[:3] == ["cleanup_receipt", "preflight", "provenance"]
    assert keys[-2:] == ["collect", "cleanup"]
    runner = (ROOT / "scripts/run_round27.sh").read_text()
    assert 'HEARTBEAT_SECONDS="${ROUND27_HEARTBEAT_SECONDS:-1800}"' in runner
    assert "--examples-file" in runner
    assert "--stop-token-id 248044 --stop-token-id 248046" in runner
    assert "--max-new-tokens 65536 --temperature 1.0" in runner
    assert "b18_gate_explicit_repeat" in runner and "c18_gate_explicit_repeat" in runner
    assert "scripts/95_capture_reset_provenance.py" in runner
    assert "scripts/97_collect_round27.py" in runner
    for forbidden in ("build_round27_candidate", "train_round27", "quantize_round27"):
        assert forbidden not in runner


def test_round27_setup_smokes_exact_runtime_contract() -> None:
    setup = (ROOT / "scripts/setup_round27.sh").read_text()
    smoke = (ROOT / "scripts/98_smoke_round27_runtime.py").read_text()
    assert "scripts/98_smoke_round27_runtime.py" in setup
    assert "build_chat_prompts" in smoke
    assert "build_sampling_params" in smoke
    assert "max_new_tokens=65536" in smoke
    assert "presence_penalty=1.5" in smoke
    assert "allowed_token_ids=keep_ids" in smoke
    assert "stop_token_ids=STOP_TOKEN_IDS" in smoke


def test_round27_document_demotes_old_holdout_and_forbids_selection() -> None:
    text = (ROOT / "experiments/rounds/r27_measurement_reset/ROUND.md").read_text()
    assert "introduces **no new compression method**" in text
    assert "labeled **development**" in text
    assert "not evaluated" in text
    assert "No denominator is silently adopted" in text
