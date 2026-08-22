#!/usr/bin/env bash
# Validate the post-cleanup Round-27 measurement-reset suite.
set -euo pipefail

./scripts/setup_round18.sh

PYTHON="${ROUND27_PYTHON:-$(command -v python)}"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
B_ADAPTER="checkpoints/r18/adapters/b_postq_jsd_r8"
C_ARTIFACT="checkpoints/r18/artifacts/c_nested_tail.pt"

"$PYTHON" scripts/94_cleanup_reset.py --check
for required in "$SHORT_SOURCE/config.json" "$B_ARTIFACT" "$B_KEEP_IDS" \
  "$B_ADAPTER/adapter_config.json" "$C_ARTIFACT" \
  experiments/rounds/r27_measurement_reset/progress-manifest.json; do
  [[ -e "$required" ]] || { echo "Round 27 prerequisite is missing: $required" >&2; exit 2; }
done

mkdir -p .work/r27
"$PYTHON" scripts/17_validate_artifact.py --artifact "$B_ARTIFACT" \
  --keep-ids "$B_KEEP_IDS" --expected-vocab-size 30000 --expected-recipe m3l4a8e8
"$PYTHON" scripts/55_validate_adapter_representation.py \
  --base-artifact "$B_ARTIFACT" --keep-ids "$B_KEEP_IDS" --adapter "$B_ADAPTER" \
  --ceiling-bytes 1682400000 --expected-rank 8 --out .work/r27/setup-b-r18-package.json
"$PYTHON" scripts/38_validate_block_adaptive_c.py --artifact "$C_ARTIFACT" \
  --ceiling-bytes 3360000000 --expected-row-block 64 --expected-tensor-bytes 3358985472
"$PYTHON" scripts/98_smoke_round27_runtime.py \
  --source "$SHORT_SOURCE" --b-keep-ids "$B_KEEP_IDS"

"$PYTHON" -m py_compile \
  scripts/94_cleanup_reset.py \
  scripts/95_capture_reset_provenance.py \
  scripts/96_compare_reset_runs.py \
  scripts/97_collect_round27.py \
  scripts/98_smoke_round27_runtime.py
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round27.py tests/test_cleanup_week2.py \
    tests/test_round23.py tests/test_merge_shards.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
echo "Round 27 setup passed; immutable measurement-reset suite is ready."
