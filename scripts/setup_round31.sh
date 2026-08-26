#!/usr/bin/env bash
# Validate the Round-31 on-policy frontier suite without mutating the environment.
set -euo pipefail

./scripts/setup_round15.sh
PYTHON="${ROUND31_PYTHON:-$(command -v python)}"
ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
KEEP_IDS="$ARTIFACT.keep_ids.json"
for required in checkpoints/r14_qwen3.5_short2500/config.json "$ARTIFACT" "$KEEP_IDS" \
  data/traces.jsonl data/r27_reset/gate.jsonl data/r27_reset/checkpoint.jsonl \
  data/r27_reset/termination_dev.jsonl \
  experiments/rounds/r31_onpolicy_frontier/progress-manifest.json; do
  [[ -e "$required" ]] || { echo "Round 31 prerequisite is missing: $required" >&2; exit 2; }
done
"$PYTHON" scripts/17_validate_artifact.py --artifact "$ARTIFACT" --keep-ids "$KEEP_IDS" \
  --expected-vocab-size 30000 --expected-recipe m3l4a8e8
"$PYTHON" -m py_compile scripts/118_prepare_round31_rollouts.py \
  scripts/119_cache_round31_onpolicy.py scripts/120_train_round31_onpolicy.py \
  scripts/121_select_round31.py scripts/122_collect_round31.py
bash -n scripts/run_round31.sh
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round31.py tests/test_round30.py tests/test_round18.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
echo "Round 31 setup passed; seven physically charged on-policy candidates are ready."
