from __future__ import annotations

import json
import math
import re
from pathlib import Path

import torch

from eaimath.a_promotion import (
    FORMAT,
    apply_butterfly,
    load_promotion_artifact,
    pack_scalar_entry,
    pack_sparse_entry,
    save_promotion_artifact,
    train_butterfly_angles,
    tensor_bytes,
)


ROOT = Path(__file__).resolve().parents[1]


def test_butterfly_inverse_is_exact_to_float_precision() -> None:
    generator = torch.Generator().manual_seed(26)
    values = torch.randn(7, 16, generator=generator)
    original = values.clone()
    angles = torch.randn(4, 8, generator=generator) * 0.2
    transformed = apply_butterfly(values, angles, block=16)
    restored = apply_butterfly(transformed, angles, block=16, inverse=True)
    assert torch.equal(values, original)
    assert torch.allclose(restored, values, atol=2e-6, rtol=2e-6)


def test_butterfly_training_survives_outer_no_grad() -> None:
    weight = torch.randn(32, 16, generator=torch.Generator().manual_seed(17))
    with torch.no_grad():
        angles, report = train_butterfly_angles(
            weight,
            kind="ternary",
            importance=None,
            block=16,
            steps=2,
            max_rows=16,
            seed=17,
        )
    assert angles.requires_grad is False
    assert angles.shape == (4, 8)
    assert report["steps"] == 2
    assert math.isfinite(report["best_weighted_mse"])


def test_scalar_codecs_round_trip_from_only_physical_tensors() -> None:
    generator = torch.Generator().manual_seed(2601)
    weight = torch.randn(12, 16, generator=generator, dtype=torch.float32)
    for kind in ("binary", "ternary"):
        entry, restored = pack_scalar_entry(weight, kind=kind, group=16)
        assert restored.shape == weight.shape
        assert torch.isfinite(restored).all()
        assert tensor_bytes(entry) < weight.numel() * weight.element_size()
        assert set(entry) >= {"packed", "scale", "shape", "group"}


def test_sparse_codec_charges_positions_values_scales_and_improves_binary() -> None:
    weight = torch.linspace(-2, 2, 16 * 16).reshape(16, 16)
    binary, _ = pack_scalar_entry(weight, kind="binary", group=16)
    sparse, restored = pack_sparse_entry(weight, group=16, outliers=2)
    binary_restored = pack_scalar_entry(weight, kind="binary", group=16)[1]
    assert (restored - weight).square().mean() < (binary_restored - weight).square().mean()
    assert sparse["positions"].shape == (16, 2)
    assert sparse["residual_codes"].shape == (16, 2)
    assert tensor_bytes(sparse) > tensor_bytes(binary)


def test_butterfly_scalar_artifact_retains_charged_angles() -> None:
    generator = torch.Generator().manual_seed(2602)
    weight = torch.randn(8, 16, generator=generator)
    angles = torch.full((int(math.log2(16)), 8), 0.1)
    entry, restored = pack_scalar_entry(
        weight,
        kind="ternary",
        group=16,
        angles=angles,
        block=16,
    )
    assert restored.shape == weight.shape
    assert entry["angles"].numel() == angles.numel()
    assert tensor_bytes(entry) >= entry["angles"].numel() * 2


def test_promotion_artifact_save_load_and_sidecar(tmp_path: Path) -> None:
    weight = torch.randn(4, 16, generator=torch.Generator().manual_seed(3))
    entry, _ = pack_sparse_entry(weight, group=16, outliers=2)
    payload = {
        "format": FORMAT,
        "kind": "sparse_magnitude",
        "state_dict": {"model.mlp.weight": entry},
        "aliases": {},
        "keep_ids": torch.arange(8, dtype=torch.int32),
        "embedding_predictor": {"basis": torch.zeros(2)},
        "report": {
            "format": FORMAT,
            "kind": "sparse_magnitude",
            # The writer must replace a stale caller estimate with bytes from
            # the exact payload it serializes.
            "tensor_bytes": 1,
            "max_repack_rmse": 0.1,
            "butterfly_modules": 0,
        },
    }
    artifact = tmp_path / "toy.pta"
    report = save_promotion_artifact(payload, artifact)
    loaded = load_promotion_artifact(artifact)
    assert loaded["format"] == FORMAT
    assert report["charged_bytes"] < 840_000_000
    sidecar = json.loads((tmp_path / "toy.pta.json").read_text())
    expected = tensor_bytes(
        {
            "state_dict": payload["state_dict"],
            "keep_ids": payload["keep_ids"],
            "embedding_predictor": payload["embedding_predictor"],
        }
    )
    assert sidecar["tensor_bytes"] == expected
    assert sidecar["sha256"]


def test_round26_manifest_and_runner_contract() -> None:
    manifest = json.loads(
        (
            ROOT
            / "experiments/rounds/r26_final_promotions/progress-manifest.json"
        ).read_text()
    )
    keys = [task["key"] for task in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 41
    assert keys[0] == "preflight" and keys[-1] == "cleanup"
    runner = (ROOT / "scripts/run_round26.sh").read_text()
    assert 'HEARTBEAT_SECONDS="${ROUND26_HEARTBEAT_SECONDS:-1800}"' in runner
    assert 'GPU_MEMORY_UTILIZATION="${ROUND26_GPU_MEMORY_UTILIZATION:-0.50}"' in runner
    assert "--max-new-tokens 32768" in runner
    assert "--repetition-penalty 1.20" in runner
    assert '--gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"' in runner
    assert '"${tag}_signal_n12_t32768_rp120" gate 12' in runner
    assert "both families did not attain nonzero n=12 correctness" in runner
    assert "scripts/89_validate_round26_artifact.py" in runner
    assert '--expected-kind "$kind" --deep >/dev/null' in runner
    assert "clean_path \"$ARTIFACT_ROOT/$tag.pta\"" in runner
    builder = (ROOT / "scripts/88_build_round26_candidate.py").read_text()
    assert builder.count('"keep_ids": stored_keep_ids') == 2
    snippets = re.findall(r'"\$PYTHON" -c \'([^\']+)\'', runner)
    assert len(snippets) >= 8
    for snippet in snippets:
        compile(snippet, "run_round26.sh:-c", "exec")


def test_round26_archived_summary_closes_every_physical_promotion() -> None:
    archived = json.loads(
        (
            ROOT
            / "experiments/rounds/r26_final_promotions/archived-summary.json"
        ).read_text()
    )
    assert archived["status"] == "complete"
    assert archived["completed_stages"] == 41
    assert archived["selection"] is None
    assert len(archived["physical_candidates"]) == 5
    assert all(
        row["charged_bytes"] < 840_000_000
        and row["n12"] == {
            "accuracy": 0.0,
            "parse": 0.0,
            "truncation": 1.0,
            "mean_tokens": 32768,
        }
        for row in archived["physical_candidates"].values()
    )
    assert archived["verdict"]["known_method_tree"].startswith("exhausted")
