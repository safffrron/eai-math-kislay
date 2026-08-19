from __future__ import annotations

from collections import Counter

import numpy as np
import torch

from eaimath.adaptive_artifact import (
    FORMAT as ADAPTIVE_FORMAT,
    load_block_adaptive_artifact,
    pack_block_adaptive_state,
    save_block_adaptive_artifact,
    tensor_payload_bytes,
    unpack_block_adaptive_state,
)
from eaimath.artifact import (
    _decode_gptq_qzeros,
    add_input_embedding_extension,
    load_artifact,
    pack_model_state,
    save_artifact,
    unpack_gptq_entry,
)
from eaimath.delta_sharing import low_rank_delta
from eaimath.extreme_quant import (
    ExtremeSpec,
    _normalized_fwht,
    _representation_bits,
    apply_extreme_recipe,
    quantize_tensor,
)
from eaimath.pack import pack_bits, pack_rows, pack_tensor, unpack_bits, unpack_rows, unpack_tensor
from eaimath.rate_distortion import Choice, allocate, quantized_bytes
from eaimath.vocab import build_keep_set
from eaimath.vllm_backend import _checkpoint_dtype


class TinyTokenizer:
    all_special_ids = [0]

    def get_vocab(self) -> dict[str, int]:
        return {"<|endoftext|>": 0, "a": 1, "bb": 2, "cc": 3, "dd": 4, "ee": 5}

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self.get_vocab().get(token)


def _adaptive_fixture() -> tuple[dict[str, torch.Tensor], dict]:
    embedding = torch.randn(8, 4, dtype=torch.bfloat16)
    mlp = torch.randn(6, 4, dtype=torch.bfloat16)
    linear = torch.randn(5, 4, dtype=torch.bfloat16)
    norm = torch.randn(4, dtype=torch.bfloat16)
    state = {
        "model.embed_tokens.weight": embedding,
        "lm_head.weight": embedding,
        "model.layers.0.mlp.up_proj.weight": mlp,
        "model.layers.0.linear_attn.out_proj.weight": linear,
        "model.layers.0.input_layernorm.weight": norm,
    }
    selected = {
        "model.embed_tokens.weight": [4],
        "model.layers.0.mlp.up_proj.weight": [4, 8, 16],
        "model.layers.0.linear_attn.out_proj.weight": [5, 5, 6],
        "model.layers.0.input_layernorm.weight": [16],
    }
    block = 2
    group = 4
    total = 0
    selectors = 0
    for name, tensor in state.items():
        if name == "lm_head.weight":
            continue
        widths = selected[name]
        adaptive = ".mlp." in name or "linear_attn" in name
        if adaptive:
            selectors += len(widths)
            total += len(widths)
            for block_index, bits in enumerate(widths):
                rows = min(block, tensor.shape[0] - block_index * block)
                total += quantized_bytes((rows, tensor.shape[1]), bits, group)
        else:
            total += quantized_bytes(tuple(tensor.shape), widths[0], group)
    report = {
        "format": ADAPTIVE_FORMAT,
        "model": "tiny",
        "budget": total + 17,
        "total_bytes": total,
        "margin_bytes": 17,
        "row_block": block,
        "group_size": group,
        "selector_bytes": selectors,
        "selected_bits": selected,
    }
    return state, report


def test_block_adaptive_artifact_has_exact_flat_tensor_bytes(tmp_path) -> None:
    state, allocation = _adaptive_fixture()
    payload, report = pack_block_adaptive_state(state, allocation)
    assert report["tensor_bytes"] == allocation["total_bytes"]
    assert report["selector_bytes"] == allocation["selector_bytes"]
    assert tensor_payload_bytes(payload["state_dict"]) == allocation["total_bytes"]
    assert all(isinstance(value, torch.Tensor) for value in payload["state_dict"].values())

    restored = unpack_block_adaptive_state(payload)
    assert restored["lm_head.weight"].data_ptr() == restored["model.embed_tokens.weight"].data_ptr()
    for name, original in state.items():
        assert restored[name].shape == original.shape
        assert (restored[name].float() - original.float()).abs().max() < 0.5

    artifact = tmp_path / "adaptive.pt"
    disk_report = save_block_adaptive_artifact(payload, artifact)
    loaded = load_block_adaptive_artifact(artifact)
    assert disk_report["disk_bytes"] == artifact.stat().st_size
    assert disk_report["sha256"]
    assert tensor_payload_bytes(loaded["state_dict"]) == allocation["total_bytes"]


def test_block_adaptive_artifact_measures_expanded_reference_error() -> None:
    state, allocation = _adaptive_fixture()
    initial, _ = pack_block_adaptive_state(state, allocation)
    expanded = unpack_block_adaptive_state(initial)
    payload, report = pack_block_adaptive_state(
        state,
        allocation,
        reference_state_dict=expanded,
    )
    assert report["error_reference"] == "expanded_fake_quant"
    assert report["max_abs_repack_error"] == 0.0
    assert torch.equal(
        unpack_block_adaptive_state(payload)["model.layers.0.mlp.up_proj.weight"],
        expanded["model.layers.0.mlp.up_proj.weight"],
    )


def test_pow2_scale_normalization_is_same_byte_and_reduces_subnormal_error() -> None:
    weight = torch.linspace(-0.001, 0.001, 4096).reshape(32, 128)
    raw = pack_tensor(weight, 12, 128, scale_normalization="none")
    normalized = pack_tensor(weight, 12, 128, scale_normalization="pow2")

    assert raw["packed"].numel() == normalized["packed"].numel()
    assert raw["scale"].numel() == normalized["scale"].numel()
    assert raw["scale"].element_size() == normalized["scale"].element_size() == 2
    assert normalized["scale_exponent"] > 0
    raw_error = (unpack_tensor(raw).float() - weight).abs().max()
    normalized_error = (unpack_tensor(normalized).float() - weight).abs().max()
    assert normalized_error < raw_error / 10


def test_block_adaptive_pow2_scales_do_not_change_tensor_bytes() -> None:
    state, allocation = _adaptive_fixture()
    raw, raw_report = pack_block_adaptive_state(state, allocation)
    normalized, normalized_report = pack_block_adaptive_state(
        state, allocation, scale_normalization="pow2"
    )
    assert tensor_payload_bytes(raw["state_dict"]) == tensor_payload_bytes(
        normalized["state_dict"]
    )
    assert raw_report["scale_normalization"] == "none"
    assert normalized_report["scale_normalization"] == "pow2"


def test_block_adaptive_artifact_rejects_uncharged_or_wrong_size() -> None:
    state, allocation = _adaptive_fixture()
    missing = dict(allocation)
    missing["selected_bits"] = dict(allocation["selected_bits"])
    missing["selected_bits"].pop("model.layers.0.input_layernorm.weight")
    try:
        pack_block_adaptive_state(state, missing)
    except KeyError as exc:
        assert "uncharged passthrough" in str(exc)
    else:
        raise AssertionError("missing allocation was accepted")

    wrong = dict(allocation)
    wrong["total_bytes"] = allocation["total_bytes"] + 1
    try:
        pack_block_adaptive_state(state, wrong)
    except ValueError as exc:
        assert "do not match allocation" in str(exc)
    else:
        raise AssertionError("wrong charged size was accepted")


def test_pack_bits_round_trip_above_uint8() -> None:
    for bits in (9, 10, 11, 12, 15):
        values = np.array([0, 1, 255, 256, (1 << bits) - 1], dtype=np.uint32)
        packed = pack_bits(values, bits)
        unpacked = unpack_bits(packed, bits, len(values))
        assert packed.nbytes == (len(values) * bits + 7) // 8
        assert np.array_equal(unpacked, values)


def test_problem_first_vocab_keeps_rare_input_before_frequent_completion() -> None:
    counts = Counter({2: 100, 3: 90, 4: 3, 5: 2})
    keep = build_keep_set(
        counts,
        TinyTokenizer(),
        target_size=4,
        priority_counts=Counter({5: 1}),
    )
    # IDs 0 and 1 are unconditional; problem token 5 wins the one remaining
    # observed slot before completion frequency is considered.
    assert keep["keep_ids"] == [0, 1, 2, 5]
    assert keep["priority_added"] == 1


def test_pack_rows_preserves_original_ids() -> None:
    weight = torch.arange(48, dtype=torch.float32).reshape(8, 6) / 16
    ids = torch.tensor([0, 3, 7])
    entry = pack_rows(weight, ids, bits=8, group_size=3)

    zero = unpack_rows(entry, fill="zero")
    mean = unpack_rows(entry, fill="mean")
    assert zero.shape == weight.shape
    assert torch.count_nonzero(zero[1]) == 0
    assert torch.equal(zero.index_select(0, ids), mean.index_select(0, ids))
    assert torch.equal(mean[1], mean[2])


def test_unpack_gptq_codes_with_uniform_zero() -> None:
    codes = np.array([[4, 5], [3, 6], [7, 0], [4, 4]], dtype=np.uint32)
    entry = {
        "kind": "gptq_codes",
        "packed": torch.from_numpy(pack_bits(codes, 3)),
        "scale": torch.tensor([[0.5, 0.25], [1.0, 2.0]], dtype=torch.float16),
        "shape": (2, 4),
        "code_shape": (4, 2),
        "bits": 3,
        "group": 2,
        "sym": True,
        "dtype": "torch.bfloat16",
        "zero_value": 4,
    }
    restored = unpack_gptq_entry(entry)
    expected = torch.tensor(
        [[0.0, -0.5, 3.0, 0.0], [0.25, 0.5, -8.0, 0.0]],
        dtype=torch.bfloat16,
    )
    assert torch.equal(restored, expected)


def test_unpack_gptq_codes_with_stored_zeros_and_group_map() -> None:
    codes = np.array([[2, 5], [6, 1]], dtype=np.uint32)
    zeros = np.array([[2, 4], [5, 1]], dtype=np.uint32)
    entry = {
        "kind": "gptq_codes",
        "packed": torch.from_numpy(pack_bits(codes, 3)),
        "scale": torch.tensor([[0.5, 0.25], [2.0, 1.5]], dtype=torch.float16),
        "shape": (2, 2),
        "code_shape": (2, 2),
        "bits": 3,
        "group": 1,
        "sym": False,
        "dtype": "torch.bfloat16",
        "zero_value": None,
        "zero_packed": torch.from_numpy(pack_bits(zeros, 3)),
        "zero_shape": (2, 2),
        "g_idx": torch.tensor([1, 0], dtype=torch.int32),
    }
    restored = unpack_gptq_entry(entry)
    expected = torch.tensor([[-6.0, 2.0], [6.0, -0.75]], dtype=torch.bfloat16)
    assert torch.equal(restored, expected)


def test_decode_three_bit_gptq_zeros_across_word_boundaries() -> None:
    # GPTQ lays 32 consecutive 3-bit values across three int32 words. Values
    # 10 and 21 straddle word boundaries, which is the case the generic
    # floor(32 / 3) == 10 pack-factor decoder cannot represent.
    expected = np.stack(
        [np.arange(64, dtype=np.uint32) % 8, np.arange(63, -1, -1, dtype=np.uint32) % 8]
    )
    packed = np.zeros((2, 6), dtype=np.uint32)
    for row in range(expected.shape[0]):
        for block in range(2):
            stream = 0
            for index, value in enumerate(expected[row, block * 32 : (block + 1) * 32]):
                stream |= int(value) << (3 * index)
            packed[row, block * 3 : block * 3 + 3] = [
                (stream >> (32 * word)) & 0xFFFFFFFF for word in range(3)
            ]

    class ThreeBitModule:
        bits = 3
        pack_dtype_bits = 32
        maxq = 7
        qzeros = torch.from_numpy(packed.view(np.int32))
        scales = torch.ones(expected.shape, dtype=torch.float16)

    decoded = _decode_gptq_qzeros(ThreeBitModule())
    assert torch.equal(decoded, torch.from_numpy(expected.astype(np.int64)))


def test_pack_model_state_deduplicates_alias_and_sparse_embedding() -> None:
    embedding = torch.randn(12, 8, dtype=torch.bfloat16)
    state = {
        "model.embed_tokens.weight": embedding,
        "lm_head.weight": embedding,
        "model.layers.0.mlp.up_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
    }
    payload, report = pack_model_state(state, [0, 1, 3, 11], group_size=4)
    assert payload["aliases"] == {"lm_head.weight": "model.embed_tokens.weight"}
    assert payload["state_dict"]["model.embed_tokens.weight"]["kind"] == "quant_rows"
    assert report["vocab_size"] == 4
    assert report["tensor_bytes"] > 0


def test_input_embedding_extension_keeps_smaller_output_allow_set() -> None:
    embedding = torch.randn(12, 8, dtype=torch.bfloat16)
    state = {
        "model.embed_tokens.weight": embedding,
        "lm_head.weight": embedding,
        "model.layers.0.mlp.up_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
    }
    payload, _ = pack_model_state(state, [0, 1, 3, 11], group_size=4)
    extension = add_input_embedding_extension(
        payload,
        embedding,
        [0, 1, 2, 3, 7, 11],
        bits=4,
        group_size=4,
    )
    assert payload["keep_ids"].tolist() == [0, 1, 3, 11]
    assert extension["extra_rows"] == 2
    assert extension["entry"]["row_ids"].tolist() == [2, 7]
    assert payload["report"]["input_vocab_size"] == 6
    assert payload["report"]["output_vocab_size"] == 4


def test_zlib_artifact_is_lossless_and_reports_physical_bytes(tmp_path) -> None:
    embedding = torch.randn(12, 8, dtype=torch.bfloat16)
    state = {
        "model.embed_tokens.weight": embedding,
        "lm_head.weight": embedding,
        "model.layers.0.mlp.up_proj.weight": torch.zeros(32, 32, dtype=torch.bfloat16),
    }
    payload, _ = pack_model_state(state, [0, 1, 3, 11], group_size=4)
    artifact = tmp_path / "artifact.ptz"
    report = save_artifact(payload, artifact, lossless_codec="zlib", zlib_level=6)
    restored = load_artifact(artifact)
    assert restored["recipe"] == payload["recipe"]
    assert torch.equal(restored["keep_ids"], payload["keep_ids"])
    assert report["lossless_codec"] == "zlib"
    assert report["disk_bytes"] == artifact.stat().st_size
    assert report["raw_artifact_bytes"] > report["disk_bytes"]


def test_lzma_artifact_is_lossless_and_reports_physical_bytes(tmp_path) -> None:
    embedding = torch.randn(12, 8, dtype=torch.bfloat16)
    state = {
        "model.embed_tokens.weight": embedding,
        "lm_head.weight": embedding,
        "model.layers.0.mlp.up_proj.weight": torch.zeros(32, 32, dtype=torch.bfloat16),
    }
    payload, _ = pack_model_state(state, [0, 1, 3, 11], group_size=4)
    artifact = tmp_path / "artifact.ptc"
    report = save_artifact(payload, artifact, lossless_codec="lzma", lzma_preset=3)
    restored = load_artifact(artifact)
    assert restored["recipe"] == payload["recipe"]
    assert torch.equal(restored["keep_ids"], payload["keep_ids"])
    assert report["lossless_codec"] == "lzma"
    assert report["lzma_preset"] == 3
    assert report["raw_artifact_bytes"] > report["disk_bytes"]


def test_pack_model_state_accepts_a_measured_mixed_recipe() -> None:
    embedding = torch.randn(12, 8, dtype=torch.bfloat16)
    state = {
        "model.embed_tokens.weight": embedding,
        "lm_head.weight": embedding,
        "model.layers.0.mlp.up_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.layers.0.linear_attn.out_proj.weight": torch.randn(
            8, 8, dtype=torch.bfloat16
        ),
        "model.layers.1.self_attn.o_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
    }
    bits = {"mlp": 3, "linear_attn": 4, "full_attn": 6, "embed": 4}
    payload, report = pack_model_state(
        state,
        [0, 1, 3, 11],
        group_size=4,
        recipe_bits=bits,
        recipe_name="m3l4a6e4",
    )
    assert payload["recipe"] == "m3l4a6e4"
    assert report["recipe_bits"] == bits
    assert payload["state_dict"]["model.embed_tokens.weight"]["bits"] == 4
    assert payload["state_dict"]["model.layers.0.linear_attn.out_proj.weight"]["bits"] == 4
    assert payload["state_dict"]["model.layers.1.self_attn.o_proj.weight"]["bits"] == 6


def test_low_rank_delta_recovers_exact_rank_one_difference() -> None:
    anchor = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    left = torch.tensor([1.0, -2.0, 0.5, 3.0]).reshape(-1, 1)
    right = torch.tensor([2.0, 1.0, -1.0, 0.5, 4.0]).reshape(1, -1)
    target = anchor + left @ right
    restored, metrics = low_rank_delta(
        anchor,
        target,
        rank=1,
        device="cpu",
        niter=2,
        seed=7,
    )
    assert torch.allclose(restored, target, atol=1e-4)
    assert metrics["relative_weight_error"] < 1e-6


def test_sparse_binary_preserves_the_largest_residual_per_group() -> None:
    weight = torch.tensor([[0.1, -0.2, 0.3, 9.0]], dtype=torch.float32)
    restored, bits, info = quantize_tensor(
        weight,
        ExtremeSpec("sparse_binary", group_size=4, outliers=1),
        seed=1,
    )
    assert restored[0, 3] == weight[0, 3]
    assert bits == 4 + 16 + 1 * (16 + 2)
    assert 0 <= info["relative_weight_error"] < 1


def test_ternary_values_have_at_most_three_levels_per_group() -> None:
    weight = torch.linspace(-2, 2, 10).reshape(2, 5)
    restored, bits, _ = quantize_tensor(
        weight,
        ExtremeSpec("ternary", group_size=5),
        seed=1,
    )
    assert all(torch.unique(row).numel() <= 3 for row in restored)
    # Five trits occupy one byte plus one BF16 scale for each of two groups.
    assert bits == 2 * (8 + 16)


def test_activation_weighted_ternary_can_change_the_selected_grid() -> None:
    weight = torch.tensor([[0.05, 0.10, 0.15, 2.0]], dtype=torch.float32)
    ordinary, ordinary_bits, _ = quantize_tensor(
        weight,
        ExtremeSpec("ternary", group_size=4),
        seed=1,
    )
    weighted, weighted_bits, info = quantize_tensor(
        weight,
        ExtremeSpec("aw_ternary", group_size=4),
        seed=1,
        importance=torch.tensor([100.0, 100.0, 100.0, 0.01]),
    )
    assert ordinary_bits == weighted_bits
    assert info["activation_weighted"] is True
    assert not torch.equal(ordinary, weighted)


def test_sigma_delta_ternary_preserves_storage_and_uses_error_feedback() -> None:
    weight = torch.tensor([[0.8, 0.8, 0.8, 0.8]], dtype=torch.float32)
    ordinary, ordinary_bits, _ = quantize_tensor(
        weight,
        ExtremeSpec("ternary", group_size=4),
        seed=1,
    )
    shaped, shaped_bits, info = quantize_tensor(
        weight,
        ExtremeSpec("sigma_ternary", group_size=4),
        seed=1,
        importance=torch.tensor([4.0, 3.0, 2.0, 1.0]),
    )
    assert shaped_bits == ordinary_bits
    assert info["error_feedback"] is True
    assert shaped.shape == ordinary.shape
    assert torch.unique(shaped).numel() <= 3


def test_structured_residual_ternary_charges_factors_and_improves_rank_one() -> None:
    left = torch.arange(1, 7, dtype=torch.float32).reshape(-1, 1)
    right = torch.tensor([[1.0, -2.0, 0.5, 3.0]])
    weight = left @ right
    ordinary, ordinary_bits, ordinary_info = quantize_tensor(
        weight,
        ExtremeSpec("ternary", group_size=4),
        seed=3,
    )
    restored, bits, info = quantize_tensor(
        weight,
        ExtremeSpec("srr_ternary", group_size=4, rank=1),
        seed=3,
    )
    assert bits == ordinary_bits + (weight.shape[0] + weight.shape[1]) * 16
    assert info["factor_values"] == weight.shape[0] + weight.shape[1]
    assert info["relative_weight_error"] < ordinary_info["relative_weight_error"]
    assert torch.allclose(restored, weight, atol=1e-4)


def test_rate_distortion_allocator_buys_highest_gain_per_byte() -> None:
    selected, total = allocate(
        {
            "a": [Choice(2, 10, 10.0), Choice(4, 20, 1.0)],
            "b": [Choice(2, 10, 10.0), Choice(4, 15, 6.0)],
        },
        budget=30,
    )
    assert total == 30
    assert selected["a"].bits == 4
    assert selected["b"].bits == 2
    assert quantized_bytes((2, 8), 4, group_size=4) == 16 * 4 // 8 + 4 * 2


def test_rate_distortion_heap_matches_reference_scan() -> None:
    options = {
        f"block-{index:03d}": [
            Choice(2, 10 + index % 3, 20.0 + index),
            Choice(4, 15 + index % 3, 12.0 + index / 2),
            Choice(8, 25 + index % 3, 2.0 + index / 10),
        ]
        for index in range(40)
    }

    def reference(rows: dict[str, list[Choice]], budget: int):
        ordered = {name: sorted(values, key=lambda row: (row.bytes, row.distortion)) for name, values in rows.items()}
        positions = {name: 0 for name in ordered}
        total = sum(values[0].bytes for values in ordered.values())
        while True:
            upgrades = []
            for name, values in ordered.items():
                position = positions[name]
                if position + 1 >= len(values):
                    continue
                current, target = values[position], values[position + 1]
                added = target.bytes - current.bytes
                gain = current.distortion - target.distortion
                if added > 0 and gain > 0 and total + added <= budget:
                    upgrades.append((gain / added, gain, -added, name))
            if not upgrades:
                break
            _ratio, _gain, neg_added, winner = max(upgrades)
            total -= neg_added
            positions[winner] += 1
        return {name: ordered[name][position] for name, position in positions.items()}, total

    minimum = sum(rows[0].bytes for rows in options.values())
    for extra in (0, 7, 53, 149, 400):
        expected, expected_total = reference(options, minimum + extra)
        actual, actual_total = allocate(options, minimum + extra)
        assert actual_total == expected_total
        assert actual == expected


def test_vector_representation_charges_indices_and_codebooks() -> None:
    spec = ExtremeSpec("vector", vector_dim=2, codebooks=2, codebook_size=4)
    # 16 weights -> 8 vectors -> 2 bits per vector per codebook, plus eight
    # two-element BF16 centroids across both books.
    assert _representation_bits(16, spec, codebook_values=16) == 8 * 2 * 2 + 16 * 16


def test_vector_quantizer_is_deterministic_and_finite() -> None:
    weight = torch.arange(64, dtype=torch.float32).reshape(8, 8) / 17
    spec = ExtremeSpec(
        "vector",
        vector_dim=4,
        codebooks=2,
        codebook_size=4,
        kmeans_iterations=2,
        kmeans_samples=16,
        assign_chunk=8,
    )
    first, first_bits, first_info = quantize_tensor(weight, spec, seed=9)
    second, second_bits, second_info = quantize_tensor(weight, spec, seed=9)
    assert torch.equal(first, second)
    assert first_bits == second_bits
    assert first_info == second_info
    assert torch.isfinite(first).all()


def test_remote_paro_checkpoint_uses_fp16_activations() -> None:
    assert _checkpoint_dtype("z-lab/Qwen3.5-4B-PARO") == "float16"


def test_normalized_hadamard_is_its_own_inverse() -> None:
    values = torch.arange(32, dtype=torch.float32).reshape(4, 8) / 7
    assert torch.allclose(_normalized_fwht(_normalized_fwht(values)), values, atol=1e-5)


def test_hadamard_codec_has_same_storage_as_coefficient_codec() -> None:
    weight = torch.linspace(-2, 2, 32).reshape(4, 8)
    transformed, transformed_bits, info = quantize_tensor(
        weight,
        ExtremeSpec("hadamard_ternary", group_size=8),
        seed=1,
    )
    _, scalar_bits, _ = quantize_tensor(
        _normalized_fwht(weight),
        ExtremeSpec("ternary", group_size=8),
        seed=1,
    )
    assert transformed_bits == scalar_bits
    assert transformed.shape == weight.shape
    assert torch.isfinite(transformed).all()
    assert 0 <= info["relative_weight_error"] < 2


def test_extreme_recipe_physically_zeros_omitted_embedding_rows() -> None:
    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(6, 4)

    model = TinyModel()
    report = apply_extreme_recipe(
        model,
        {"embed": ExtremeSpec("int8", group_size=4)},
        device="cpu",
        stored_vocab_rows=2,
        stored_vocab_ids=[1, 4],
    )
    omitted = torch.tensor([0, 2, 3, 5])
    assert torch.count_nonzero(model.embed_tokens.weight.index_select(0, omitted)) == 0
    assert torch.count_nonzero(model.embed_tokens.weight[1]) > 0
    assert report["omitted_embedding_rows_zeroed"] is True
