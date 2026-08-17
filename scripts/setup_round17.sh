#!/usr/bin/env bash
# Round 17 adds no dependency; validate the gradient-allocation implementation.
set -euo pipefail

./scripts/setup_round15.sh

PYTHON="${ROUND17_PYTHON:-$(command -v python)}"
"$PYTHON" -m pytest tests/test_round17.py tests/test_round16.py tests/test_pack.py -q
"$PYTHON" -m py_compile \
  scripts/33_build_block_adaptive_c.py \
  scripts/51_capture_fisher_sensitivity.py \
  scripts/52_collect_round17.py
echo "Round 17 setup passed; Fisher capture and physical allocation suite are ready."
