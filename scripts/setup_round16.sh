#!/usr/bin/env bash
# Round 16 uses the verified one-environment stack. It adds no dependency.
set -euo pipefail

./scripts/setup_round15.sh

PYTHON="${ROUND16_PYTHON:-$(command -v python)}"
"$PYTHON" - <<'PY'
import torch
from eaimath.pack import pack_tensor, unpack_tensor

weight = torch.linspace(-0.02, 0.02, 512, dtype=torch.float32).reshape(4, 128)
raw = pack_tensor(weight, 12, 128, scale_normalization="none")
pow2 = pack_tensor(weight, 12, 128, scale_normalization="pow2")
if raw["packed"].numel() != pow2["packed"].numel():
    raise SystemExit("scale normalization changed code-stream bytes")
if raw["scale"].numel() != pow2["scale"].numel():
    raise SystemExit("scale normalization changed scale-stream bytes")
if pow2["scale_exponent"] == 0:
    raise SystemExit("tiny-scale smoke did not select a block-floating exponent")
if not torch.isfinite(unpack_tensor(pow2)).all():
    raise SystemExit("block-floating scale smoke produced non-finite weights")
print("Round 16 setup passed; same-byte block-floating scale codec is healthy.")
PY
