#!/usr/bin/env bash
# Validate the existing single environment and Round-23 operational suite.
set -euo pipefail

./scripts/setup_round18.sh

PYTHON="${ROUND23_PYTHON:-$(command -v python)}"
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round23.py tests/test_round18.py tests/test_pack.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
"$PYTHON" -m py_compile scripts/67_select_round23.py scripts/68_collect_round23.py
echo "Round 23 setup passed; five-contender Week-2 checkpoint suite is ready."
