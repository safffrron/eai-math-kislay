#!/usr/bin/env bash
# Round 25 uses only the verified project environment and retained artifacts.
set -euo pipefail

./scripts/setup_round18.sh

PYTHON="${ROUND25_PYTHON:-$(command -v python)}"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
B_ADAPTER="checkpoints/r18/adapters/b_postq_jsd_r8"

for required in "$SHORT_SOURCE/config.json" "$B_ARTIFACT" "$B_KEEP_IDS" \
  "$B_ADAPTER/adapter_config.json" \
  experiments/rounds/r25_trajectory_code_qat/progress-manifest.json; do
  [[ -e "$required" ]] || { echo "Round 25 prerequisite is missing: $required" >&2; exit 2; }
done

"$PYTHON" scripts/17_validate_artifact.py \
  --artifact "$B_ARTIFACT" --keep-ids "$B_KEEP_IDS" \
  --expected-vocab-size 30000 --expected-recipe m3l4a8e8
"$PYTHON" -m py_compile \
  src/eaimath/code_qat.py \
  src/eaimath/tree_exhaustion.py \
  scripts/79_train_code_qat.py \
  scripts/80_validate_code_qat.py \
  scripts/81_select_round25.py \
  scripts/82_collect_round25.py \
  scripts/83_capture_tree_exhaustion.py \
  scripts/84_probe_tree_family.py \
  scripts/85_freeze_tree_exhaustion.py \
  scripts/86_migrate_round25_progress.py
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round25.py tests/test_round24.py tests/test_pack.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
echo "Round 25 setup passed; 14 remaining-tree gates and four direct realized-code training arms are ready."
