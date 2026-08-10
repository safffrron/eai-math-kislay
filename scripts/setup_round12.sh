#!/usr/bin/env bash
# Add only Round-12's two lightweight Python plugins to the already verified
# one-environment stack.  Torch, Transformers, vLLM, GPTQModel, protobuf and
# CUTLASS are version-audited before and after; this script never upgrades them.
set -euo pipefail

PYTHON="${ROUND12_PYTHON:-$(command -v python)}"

snapshot_core() {
  "$PYTHON" -c 'import importlib.metadata as m; names=("torch","transformers","vllm","gptqmodel","protobuf","nvidia-cutlass-dsl"); print("|".join(f"{n}={m.version(n)}" for n in names))'
}

BEFORE="$(snapshot_core)"
echo "verified core before: $BEFORE"

if ! "$PYTHON" -c 'import peft; assert peft.__version__ == "0.18.0"' >/dev/null 2>&1; then
  "$PYTHON" -m pip install --no-deps "peft==0.18.0"
fi

if ! "$PYTHON" -c 'import importlib.metadata as m; assert m.version("paroquant") == "0.1.16"' >/dev/null 2>&1; then
  "$PYTHON" -m pip install --no-deps "paroquant==0.1.16"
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
import peft
import paroquant

entrypoints = metadata.entry_points(group="vllm.general_plugins")
if not any(point.name == "paroquant" for point in entrypoints):
    raise SystemExit("paroquant installed without its vLLM plugin entry point")
print(f"peft=={peft.__version__}")
print(f"paroquant=={metadata.version('paroquant')} (vLLM plugin registered)")
print("Round 12 setup passed; the verified core environment is unchanged.")
PY
