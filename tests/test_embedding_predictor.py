from __future__ import annotations

import torch

from eaimath.embedding_predictor import (
    FEATURE_DIM,
    fit_token_predictor,
    predict_token_rows,
    token_string_features,
)


class FakeTokenizer:
    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [f"tok_{value:03d}" for value in ids]


def test_token_features_are_deterministic_and_fixed_width() -> None:
    tokenizer = FakeTokenizer()
    ids = torch.tensor([0, 7, 19])
    first = token_string_features(tokenizer, ids)
    second = token_string_features(tokenizer, ids)
    assert first.shape == (3, FEATURE_DIM)
    assert torch.equal(first, second)
    assert torch.all(first[:, 256:].sum(dim=1) == 3)


def test_predictor_round_trip_has_small_fixed_payload() -> None:
    tokenizer = FakeTokenizer()
    ids = torch.arange(96)
    features = token_string_features(tokenizer, ids)
    generator = torch.Generator().manual_seed(7)
    true_basis = torch.randn(FEATURE_DIM, 32, generator=generator) / 10
    weight = features @ true_basis
    entry, report = fit_token_predictor(
        weight,
        tokenizer,
        sample_size=96,
        heldout_size=16,
        ridge=1e-4,
    )
    restored = predict_token_rows(entry, tokenizer, batch_size=17).float()
    assert restored.shape == weight.shape
    # Payload depends on feature and hidden width, not vocabulary size.
    assert report["stored_bytes"] < 10_000
    assert torch.nn.functional.cosine_similarity(restored, weight, dim=1).mean() > 0.99
