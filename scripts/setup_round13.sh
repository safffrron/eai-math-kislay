#!/usr/bin/env bash
# Round 13 uses only the verified Round-8 stack. It deliberately does not
# install CAT-Q/TWLA research environments into the user's single environment.
set -euo pipefail

PYTHON="${ROUND13_PYTHON:-$(command -v python)}"
"$PYTHON" - <<'PY'
import importlib.metadata as metadata

expected = {
    "transformers": "5.14.1",
    "vllm": "0.19.1",
    "protobuf": "6.33.6",
}
for package, version in expected.items():
    actual = metadata.version(package)
    if actual != version:
        raise SystemExit(f"{package}=={actual}; Round 13 requires verified {version}")

import gptqmodel  # noqa: F401
import torch
import eaimath  # noqa: F401

print(f"torch=={torch.__version__}")
print("Round 13 setup passed; no package was installed or changed.")
PY
