#!/usr/bin/env bash
# Add only GSQ's lightweight Lion optimizer to the verified environment. The
# upstream Torch/vLLM environment is deliberately not installed.
set -euo pipefail

PYTHON="${ROUND14_PYTHON:-$(command -v python)}"
GSQ_DIR=".round14/GSQ"
PIN="03fc16484c369e3127225615d5e03e8d3a6043e3"
PATCH="experiments/rounds/r14_refinement_gsq/gsq-eaimath.patch"

snapshot_core() {
  "$PYTHON" -c 'import importlib.metadata as m; names=("torch","transformers","vllm","gptqmodel","protobuf","nvidia-cutlass-dsl"); print("|".join(f"{n}={m.version(n)}" for n in names))'
}

BEFORE="$(snapshot_core)"
echo "verified core before: $BEFORE"
if ! "$PYTHON" -c 'import lion_pytorch; import importlib.metadata as m; assert m.version("lion-pytorch") == "0.2.3"' >/dev/null 2>&1; then
  "$PYTHON" -m pip install --no-deps "lion-pytorch==0.2.3"
fi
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

mkdir -p .round14
if [[ ! -d "$GSQ_DIR/.git" ]]; then
  git clone https://github.com/IST-DASLab/GSQ.git "$GSQ_DIR"
fi
git -C "$GSQ_DIR" fetch origin "$PIN"
# The checkout is a disposable, pinned dependency under ignored .round14.
# Force it back to the audited revision so an updated compatibility patch can
# replace the previous one deterministically after a project git pull.
git -C "$GSQ_DIR" checkout --force --detach "$PIN"
git -C "$GSQ_DIR" apply --recount --check "$(pwd)/$PATCH"
git -C "$GSQ_DIR" apply --recount "$(pwd)/$PATCH"
cp experiments/rounds/r14_refinement_gsq/wandb.py "$GSQ_DIR/wandb.py"

"$PYTHON" - <<'PY'
import importlib.metadata as metadata
for package, expected in {
    "transformers": "5.14.1", "vllm": "0.19.1", "protobuf": "6.33.6",
    "lion-pytorch": "0.2.3", "peft": "0.18.0",
}.items():
    actual = metadata.version(package)
    if actual != expected:
        raise SystemExit(f"{package}=={actual}; Round 14 requires {expected}")
import compressed_tensors, lion_pytorch, torch, yaml  # noqa: F401
print(f"torch=={torch.__version__}")
print("Round 14 setup passed; pinned GSQ source and compatibility patch are ready.")
PY

PYTHONPATH="$GSQ_DIR" "$PYTHON" - <<'PY'
from transformers import AutoConfig
import torch
from src.models.qwen35 import Qwen35Wrapper
from src.prior.gptq import hessian_weighted_loss

config = AutoConfig.from_pretrained("Qwen/Qwen3.5-4B", trust_remote_code=True)
text = getattr(config, "text_config", config)
layer_types = list(getattr(text, "layer_types", ()))
if len(layer_types) != int(text.num_hidden_layers):
    raise SystemExit(f"Qwen3.5 layer-type metadata incomplete: {len(layer_types)}")
wrapper = object.__new__(Qwen35Wrapper)
wrapper.layer_types = layer_types
linear = sum(wrapper._is_linear_attention_layer(i) for i in range(len(layer_types)))
if linear != 24 or len(layer_types) - linear != 8:
    raise SystemExit(f"unexpected Qwen3.5 layer split: linear={linear}, full={len(layer_types)-linear}")
print("GSQ Qwen3.5 layer routing smoke passed: 24 linear-attention + 8 full-attention.")

reference = torch.zeros((2, 3), dtype=torch.bfloat16)
quantized = torch.ones((2, 3), dtype=torch.float32, requires_grad=True)
hessian = torch.eye(3, dtype=torch.bfloat16)
loss = hessian_weighted_loss(reference, quantized, hessian)
loss.backward()
if not torch.isfinite(loss) or quantized.grad is None or not torch.isfinite(quantized.grad).all():
    raise SystemExit("GSQ mixed-precision Hessian loss smoke failed")
print("GSQ ternary mixed-precision loss/gradient smoke passed.")
PY
