#!/usr/bin/env bash
# Round 26 adds no package; validate its exact physical promotion pipeline.
set -euo pipefail

./scripts/setup_round15.sh

PYTHON="${ROUND26_PYTHON:-$(command -v python)}"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"

for required in "$SHORT_SOURCE/config.json" "$B_ARTIFACT" "$B_KEEP_IDS" \
  experiments/rounds/r26_final_promotions/progress-manifest.json; do
  [[ -e "$required" ]] || { echo "Round 26 prerequisite is missing: $required" >&2; exit 2; }
done

"$PYTHON" scripts/17_validate_artifact.py --artifact "$B_ARTIFACT" \
  --keep-ids "$B_KEEP_IDS" --expected-vocab-size 30000 \
  --expected-recipe m3l4a8e8
"$PYTHON" -m py_compile \
  src/eaimath/a_promotion.py \
  scripts/87_prepare_round26_shared.py \
  scripts/88_build_round26_candidate.py \
  scripts/89_validate_round26_artifact.py \
  scripts/90_restore_round26_artifact.py \
  scripts/91_probe_round26_bridge.py \
  scripts/92_select_round26.py \
  scripts/93_collect_round26.py
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round26.py tests/test_round25.py tests/test_pack.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
echo "Round 26 setup passed; final physical Bucket-A promotion suite is ready."
