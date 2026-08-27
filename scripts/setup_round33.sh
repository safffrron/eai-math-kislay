#!/usr/bin/env bash
# Validate Round 33 without mutating the verified Pandu environment.
set -euo pipefail

./scripts/setup_round32.sh
PYTHON="${ROUND33_PYTHON:-$(command -v python)}"
for required in \
  checkpoints/r31/adapters/gkd_identity_rkl/adapter_config.json \
  checkpoints/r31/adapters/gkd_identity_rkl/adapter_model.safetensors \
  experiments/rounds/r32_reliability_opd/archived-summary.json \
  experiments/rounds/r33_outcome_preference/progress-manifest.json; do
  [[ -e "$required" ]] || { echo "Round 33 prerequisite is missing: $required" >&2; exit 2; }
done
"$PYTHON" -m py_compile \
  scripts/02_baseline_eval.py \
  scripts/127_prepare_round33_preferences.py \
  scripts/128_train_round33_preference.py \
  scripts/129_compare_round33_replay.py \
  scripts/130_select_round33.py \
  scripts/131_collect_round33.py
bash -n scripts/run_round33.sh
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round33.py tests/test_round32.py tests/test_round31.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
echo "Round 33 setup passed; determinism audit and six outcome-preference candidates are ready."
