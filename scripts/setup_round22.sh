#!/usr/bin/env bash
# Reuse the verified environment and validate Round 22 without a second env.
set -euo pipefail

./scripts/setup_round21.sh

PYTHON="${ROUND22_PYTHON:-$(command -v python)}"
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round22.py tests/test_round21.py tests/test_pack.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
"$PYTHON" -m py_compile \
  scripts/64_build_aaac_codec_family.py \
  scripts/65_build_stochastic_grid_family.py \
  scripts/66_collect_round22.py
echo "Round 22 setup passed; 9-artifact entropy/stochastic suite is ready."
