#!/usr/bin/env bash
# Validate Round 28 without changing the verified project environment.
set -euo pipefail

./scripts/setup_round15.sh

PYTHON="${ROUND28_PYTHON:-$(command -v python)}"
SOURCE="checkpoints/r14_qwen3.5_short2500"
ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
KEEP_IDS="$ARTIFACT.keep_ids.json"

for required in "$SOURCE/config.json" "$ARTIFACT" "$KEEP_IDS" \
  data/r27_reset/gate.jsonl data/r27_reset/checkpoint.jsonl \
  data/r27_reset/termination_dev.jsonl data/traces.jsonl \
  experiments/rounds/r28_global_frontier/progress-manifest.json; do
  [[ -e "$required" ]] || { echo "Round 28 prerequisite is missing: $required" >&2; exit 2; }
done

"$PYTHON" scripts/17_validate_artifact.py --artifact "$ARTIFACT" --keep-ids "$KEEP_IDS" \
  --expected-vocab-size 30000 --expected-recipe m3l4a8e8
"$PYTHON" scripts/98_smoke_round27_runtime.py --source "$SOURCE" --b-keep-ids "$KEEP_IDS"
"$PYTHON" -m py_compile \
  src/eaimath/qad_grid.py \
  scripts/100_probe_round28_frontier.py \
  scripts/101_train_round28_qad_shard.py \
  scripts/102_merge_round28_qad.py \
  scripts/103_select_round28.py \
  scripts/104_collect_round28.py \
  scripts/105_train_round28_global_qad.py
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round28.py tests/test_round27.py tests/test_pack.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
echo "Round 28 setup passed; 8 breadth screens and 4 exact-grid QAD arms are ready."
