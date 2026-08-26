from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_grouped_reverse_kl_is_zero_at_matching_distribution() -> None:
    trainer = load_script("120_train_round31_onpolicy.py")
    probabilities = torch.tensor([[0.6, 0.3, 0.1]], dtype=torch.float32)
    logits = probabilities.log()
    hard, reverse, jsd, mass = trainer.grouped_losses(
        logits, torch.tensor([0]), torch.tensor([[0, 1]]),
        torch.tensor([[0.6, 0.3]]), torch.tensor([0.1]), 1.0,
    )
    assert torch.isfinite(hard)
    assert abs(float(reverse)) < 1e-6
    assert abs(float(jsd)) < 1e-6
    assert abs(mass - 0.9) < 1e-6


def test_prefix_sampler_preserves_boundaries() -> None:
    cache = load_script("119_cache_round31_onpolicy.py")
    assert cache.evenly_spaced(4, 8).tolist() == [0, 1, 2, 3]
    chosen = cache.evenly_spaced(100, 8).tolist()
    assert len(chosen) == 8
    assert chosen[0] == 0 and chosen[-1] == 99


def test_round31_manifest_and_runner_contract() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r31_onpolicy_frontier/progress-manifest.json").read_text()
    )
    keys = [row["key"] for row in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 83
    runner = (ROOT / "scripts/run_round31.sh").read_text()
    assert 'GPU_MEMORY_UTILIZATION="${ROUND31_GPU_MEMORY_UTILIZATION:-0.92}"' in runner
    assert "--max-new-tokens 8192 --temperature 1 --top-p 1 --top-k -1" in runner
    assert 'max_tokens="${8:-32768}"' in runner
    assert "3103 65536" in runner
    for candidate in (
        "gkd_identity_rkl", "crisp_concise_rkl_lr1", "crisp_concise_rkl_lr5",
        "crisp_adaptive_rkl", "crisp_concise_jsd", "crisp_trajectory_rkl",
        "crisp_refresh2",
    ):
        assert candidate in runner


def test_round31_design_records_primary_sources_and_generation_selection() -> None:
    design = (ROOT / "experiments/rounds/r31_onpolicy_frontier/ROUND.md").read_text()
    assert "2306.13649" in design
    assert "2603.05433" in design
    assert "2602.15260" in design
    assert "cross-arm promotion uses generation only" in design


def test_paired_collector_keeps_replicates_with_duplicate_example_ids(tmp_path) -> None:
    collector = load_script("122_collect_round31.py")
    collector.ROOT = tmp_path
    for suffix, control_correct, candidate_correct in (
        ("a", True, False), ("b", False, True)
    ):
        control = tmp_path / f"b_r13_n560_{suffix}"
        candidate = tmp_path / f"b_winner_n560_{suffix}"
        control.mkdir(); candidate.mkdir()
        (control / "generations.jsonl").write_text(json.dumps({
            "example_id": "same-id", "correct": control_correct,
            "num_generated_tokens": 10,
        }) + "\n")
        (candidate / "generations.jsonl").write_text(json.dumps({
            "example_id": "same-id", "correct": candidate_correct,
            "num_generated_tokens": 9,
        }) + "\n")
    result = collector.paired("winner", "n560")
    assert result is not None
    assert result["shared"] == 2
    assert result["r13_only"] == result["candidate_only"] == 1
    assert result["replicates"]["a"]["shared"] == 1
    assert result["replicates"]["b"]["shared"] == 1


def test_round31_frozen_evidence_matches_checkpoint_decision() -> None:
    archive = json.loads(
        (ROOT / "experiments/rounds/r31_onpolicy_frontier/archived-summary.json").read_text()
    )
    assert archive["status"] == "complete"
    assert archive["completed_stages"] == archive["total_stages"] == 83
    pooled = archive["generation"]["n560"]
    assert pooled["gkd_identity_rkl"]["pooled_correct"] == 984
    assert pooled["r13"]["pooled_correct"] == 960
    assert pooled["crisp_adaptive_rkl"]["pooled_correct"] == 950
    by_dataset = archive["generation"]["n560_pooled_by_dataset"]
    assert by_dataset["gkd_identity_rkl"]["aime25"] - by_dataset["r13"]["aime25"] == 5
    assert by_dataset["gkd_identity_rkl"]["hmmt_feb25"] - by_dataset["r13"]["hmmt_feb25"] == 10
    assert by_dataset["gkd_identity_rkl"]["math500"] - by_dataset["r13"]["math500"] == 9
    termination = archive["generation"]["term65"]
    assert termination["gkd_identity_rkl"]["correct"] == 23
    assert termination["r13"]["correct"] == 25
    assert archive["decision"]["matched_checkpoint_frontier_moved"] is True
    assert archive["decision"]["absolute_robust_frontier_confirmed"] is False

    checkpoint = (ROOT / "docs/checkpoints/CHECKPOINT-13.md").read_text()
    assert "provisional matched checkpoint frontier" in checkpoint
    assert "984/1120" in checkpoint
    assert "23/60" in checkpoint
