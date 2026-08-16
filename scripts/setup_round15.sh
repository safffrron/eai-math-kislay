#!/usr/bin/env bash
# Round 15 reuses the verified one-environment stack and only ensures the
# already-audited dense-LoRA dependency is present. No core package is upgraded.
set -euo pipefail

PYTHON="${ROUND15_PYTHON:-$(command -v python)}"

snapshot_core() {
  "$PYTHON" -c 'import importlib.metadata as m; names=("torch","transformers","vllm","gptqmodel","protobuf","nvidia-cutlass-dsl"); print("|".join(f"{n}={m.version(n)}" for n in names))'
}

BEFORE="$(snapshot_core)"
echo "verified core before: $BEFORE"
if ! "$PYTHON" -c 'import peft; assert peft.__version__ == "0.18.0"' >/dev/null 2>&1; then
  "$PYTHON" -m pip install --no-deps "peft==0.18.0"
fi
AFTER="$(snapshot_core)"
if [[ "$BEFORE" != "$AFTER" ]]; then
  echo "ABORT: a verified core package changed unexpectedly." >&2
  echo "before: $BEFORE" >&2
  echo "after:  $AFTER" >&2
  exit 1
fi

"$PYTHON" - <<'PY'
import importlib.metadata as metadata

for package, expected in {
    "torch": "2.10.0",
    "transformers": "5.14.1",
    "vllm": "0.19.1",
    "gptqmodel": "7.3.2",
    "protobuf": "6.33.6",
    "peft": "0.18.0",
}.items():
    actual = metadata.version(package)
    if actual != expected:
        raise SystemExit(f"{package}=={actual}; Round 15 requires {expected}")

import torch
from eaimath.peft_compat import prepare_dense_lora_dispatch
from peft import LoraConfig, get_peft_model


class DenseSmoke(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4, bias=False)


dense = DenseSmoke()
if not prepare_dense_lora_dispatch(dense):
    raise SystemExit("dense PEFT smoke was incorrectly classified as runtime-quantized")
adapted = get_peft_model(
    dense,
    LoraConfig(r=2, lora_alpha=4, target_modules=["proj"], bias="none"),
)
if not any("lora_" in name for name, _ in adapted.named_parameters()):
    raise SystemExit("PEFT dense-LoRA smoke did not inject adapter parameters")
print("Round 15 setup passed; the verified core environment is unchanged.")
PY
