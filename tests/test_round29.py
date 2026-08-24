from __future__ import annotations

import json
import subprocess
from pathlib import Path

import torch

from eaimath.frontier_physical import (
    pack_astc_6x6,
    pack_patch_tiles,
    pack_slim_2of4,
    pack_structured_axis,
    unpack_astc_6x6,
    unpack_patch_tiles,
    unpack_slim_2of4,
    unpack_structured_axis,
)


ROOT = Path(__file__).resolve().parents[1]


def test_astc_payload_is_exactly_128_bits_per_padded_block() -> None:
    weight = torch.linspace(-1, 1, 5 * 73, dtype=torch.bfloat16).reshape(5, 73)
    entry, report = pack_astc_6x6(weight)
    restored = unpack_astc_6x6(entry)
    assert restored.shape == weight.shape
    assert torch.isfinite(restored).all()
    assert report["payload_bytes"] == report["blocks"] * 16
    assert report["rmse"] < 0.02


def test_slim_2of4_roundtrip_and_physical_sparsity() -> None:
    torch.manual_seed(29)
    weight = torch.randn(16, 128, dtype=torch.float32) * 0.05
    entry, report = pack_slim_2of4(
        weight, importance=torch.linspace(0.5, 1.5, 128), rank=2, seed=29
    )
    restored = unpack_slim_2of4(entry)
    assert restored.shape == weight.shape
    assert torch.isfinite(restored).all()
    assert entry["rank"] == report["rank"] == 2
    assert entry["values"].numel() == weight.numel() // 4


def test_patch_tiles_store_both_dense_and_sparse_tiles() -> None:
    torch.manual_seed(30)
    weight = torch.randn(128, 256, dtype=torch.float32) * 0.04
    entry, report = pack_patch_tiles(
        weight,
        importance=torch.ones(256),
        rank=2,
        dense_fraction=0.25,
        seed=30,
    )
    restored = unpack_patch_tiles(entry)
    assert restored.shape == weight.shape
    assert torch.isfinite(restored).all()
    assert 0 < entry["dense_count"] < entry["tile_count"]
    assert report["dense_tiles"] == entry["dense_count"]


def test_structured_axis_scatter_is_exactly_zero_off_subnet() -> None:
    weight = torch.arange(8 * 128, dtype=torch.float32).reshape(8, 128) / 100
    ids = torch.tensor([0, 2, 5, 7])
    rows = unpack_structured_axis(pack_structured_axis(weight, ids, axis=0))
    assert torch.count_nonzero(rows[[1, 3, 4, 6]]) == 0
    assert rows[ids].abs().sum() > 0


def test_round29_manifest_runner_and_codec_contract(tmp_path: Path) -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r29_physical_frontier/progress-manifest.json").read_text()
    )
    keys = [row["key"] for row in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 78
    runner = (ROOT / "scripts/run_round29.sh").read_text()
    assert 'GPU_MEMORY_UTILIZATION="${ROUND29_GPU_MEMORY_UTILIZATION:-0.92}"' in runner
    assert "one full-model builder per GPU" in runner
    assert "--max-new-tokens 32768" in runner
    assert "--max-new-tokens 65536" in runner
    collector = (ROOT / "scripts/109_collect_round29.py").read_text()
    assert 'ROOT / "live-archive.json"' in collector
    assert 'ROOT / "archived-summary.json"' not in collector
    for candidate in (
        "astc20", "astc50", "slim_r8", "slim_r32",
        "patch_r8", "patch_r32", "width_k7296", "width_k6912",
    ):
        assert candidate in runner

    codec = tmp_path / "codec"
    subprocess.run(
        ["g++", "-O2", "-std=c++17", str(ROOT / "scripts/round29_tile_rans.cpp"), "-o", str(codec)],
        check=True,
    )
    source = tmp_path / "source"; encoded = tmp_path / "encoded"; decoded = tmp_path / "decoded"
    source.write_bytes(bytes(range(256)) * 31 + b"reasoning" * 1000)
    subprocess.run([str(codec), "encode", str(source), str(encoded)], check=True)
    subprocess.run([str(codec), "decode", str(encoded), str(decoded)], check=True)
    assert decoded.read_bytes() == source.read_bytes()
