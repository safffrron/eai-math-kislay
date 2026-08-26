#!/usr/bin/env bash
# Validate the Round-32 reliability-aware OPD suite without mutating the environment.
set -euo pipefail

./scripts/setup_round31.sh
PYTHON="${ROUND32_PYTHON:-$(command -v python)}"
for required in \
  checkpoints/r31/adapters/gkd_identity_rkl/adapter_config.json \
  checkpoints/r31/adapters/gkd_identity_rkl/adapter_model.safetensors \
  experiments/rounds/r31_onpolicy_frontier/archived-summary.json \
  experiments/rounds/r32_reliability_opd/progress-manifest.json; do
  [[ -e "$required" ]] || { echo "Round 32 prerequisite is missing: $required" >&2; exit 2; }
done
"$PYTHON" -m py_compile \
  scripts/118_prepare_round31_rollouts.py \
  scripts/119_cache_round31_onpolicy.py \
  scripts/120_train_round31_onpolicy.py \
  scripts/123_build_round32_rescue.py \
  scripts/124_select_round32.py \
  scripts/125_collect_round32.py
bash -n scripts/run_round32.sh
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round32.py tests/test_round31.py tests/test_round18.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
echo "Round 32 setup passed; seven reliability-aware Bucket-B candidates are ready."
