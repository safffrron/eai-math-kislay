#!/usr/bin/env bash
# Validate Round 30 without changing the verified eai package set.
set -euo pipefail

./scripts/setup_round15.sh

PYTHON="${ROUND30_PYTHON:-$(command -v python)}"
SOURCE="checkpoints/r14_qwen3.5_short2500"
ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
KEEP_IDS="$ARTIFACT.keep_ids.json"
for required in "$SOURCE/config.json" "$ARTIFACT" "$KEEP_IDS" data/traces.jsonl \
  data/r27_reset/gate.jsonl data/r27_reset/checkpoint.jsonl \
  data/r27_reset/termination_dev.jsonl \
  experiments/rounds/r30_structured_recovery/progress-manifest.json; do
  [[ -e "$required" ]] || { echo "Round 30 prerequisite is missing: $required" >&2; exit 2; }
done

"$PYTHON" scripts/17_validate_artifact.py --artifact "$ARTIFACT" --keep-ids "$KEEP_IDS" \
  --expected-vocab-size 30000 --expected-recipe m3l4a8e8
"$PYTHON" -m py_compile \
  src/eaimath/structured_qad.py \
  scripts/110_build_round30_width.py \
  scripts/111_cache_round30_teacher.py \
  scripts/112_train_round30_structured.py \
  scripts/113_narrow_round30_artifact.py \
  scripts/114_validate_round30.py \
  scripts/115_select_round30.py \
  scripts/116_collect_round30.py \
  scripts/117_finalize_round30_progressive.py
bash -n scripts/run_round30.sh
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round30.py tests/test_round29.py tests/test_pack.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
echo "Round 30 setup passed; five physically charged structured-recovery arms are ready."
