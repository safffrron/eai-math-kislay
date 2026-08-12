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
git -C "$GSQ_DIR" checkout --detach "$PIN"
if git -C "$GSQ_DIR" apply --recount --check "$(pwd)/$PATCH"; then
  git -C "$GSQ_DIR" apply --recount "$(pwd)/$PATCH"
elif ! git -C "$GSQ_DIR" apply --recount --reverse --check "$(pwd)/$PATCH"; then
  echo "ABORT: local GSQ compatibility patch neither applies nor is already applied." >&2
  exit 1
fi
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
