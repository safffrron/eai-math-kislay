#!/usr/bin/env bash
# Reuse the verified one-environment stack and validate Round 20 locally.
set -euo pipefail

./scripts/setup_round19.sh

PYTHON="${ROUND20_PYTHON:-$(command -v python)}"
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round20.py tests/test_round19.py tests/test_round18.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
"$PYTHON" -m py_compile scripts/54_distill_quantized_adapter.py scripts/60_collect_round20.py
echo "Round 20 setup passed; 6-arm held-out/structural suite is ready."
