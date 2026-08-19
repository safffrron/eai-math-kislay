#!/usr/bin/env bash
# Reuse the verified environment and validate Round 21 without a second env.
set -euo pipefail

./scripts/setup_round20.sh

PYTHON="${ROUND21_PYTHON:-$(command -v python)}"
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round21.py tests/test_round20.py tests/test_pack.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
"$PYTHON" -m py_compile \
  src/eaimath/artifact_refine.py \
  scripts/61_build_grid_projection_family.py \
  scripts/62_build_aaac_artifact_family.py \
  scripts/63_collect_round21.py
echo "Round 21 setup passed; 8-artifact grid/codebook suite is ready."
