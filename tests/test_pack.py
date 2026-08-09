from __future__ import annotations

import numpy as np
import torch

from eaimath.artifact import _decode_gptq_qzeros, pack_model_state, unpack_gptq_entry
from eaimath.pack import pack_bits, pack_rows, unpack_rows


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
