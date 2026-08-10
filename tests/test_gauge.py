from __future__ import annotations

import torch

from eaimath.gauge import balance_up_down, gated_mlp_output


def test_up_down_gauge_preserves_gated_mlp_function() -> None:
    generator = torch.Generator().manual_seed(17)
    inputs = torch.randn(5, 8, generator=generator)
    gate = torch.randn(16, 8, generator=generator)
    up = torch.randn(16, 8, generator=generator)
    down = torch.randn(8, 16, generator=generator)
    before = gated_mlp_output(inputs, gate, up, down)
    balanced_up, balanced_down, report = balance_up_down(up, down)
    after = gated_mlp_output(inputs, gate, balanced_up, balanced_down)
    assert torch.allclose(before, after, rtol=1e-5, atol=1e-5)
    assert report["payload_bytes"] == 0
    assert report["mean_norm_ratio_after"] <= report["mean_norm_ratio_before"]


def test_gauge_scale_clamp_stays_finite() -> None:
    up = torch.zeros(4, 8)
    down = torch.ones(3, 4)
    balanced_up, balanced_down, report = balance_up_down(up, down)
    assert torch.isfinite(balanced_up).all()
    assert torch.isfinite(balanced_down).all()
    assert report["clamped_high"] == 4
