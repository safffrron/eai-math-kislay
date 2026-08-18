#!/usr/bin/env bash
# Round 19 reuses the verified environment and validates the new research suite.
set -euo pipefail

./scripts/setup_round18.sh

PYTHON="${ROUND19_PYTHON:-$(command -v python)}"
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round19.py tests/test_round18.py tests/test_round17.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
"$PYTHON" -m py_compile \
  scripts/54_distill_quantized_adapter.py \
  scripts/58_blend_fisher_sensitivity.py \
  scripts/59_collect_round19.py
echo "Round 19 setup passed; 8-arm replication and distillation suite is ready."
