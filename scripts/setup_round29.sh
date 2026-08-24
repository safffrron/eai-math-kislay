#!/usr/bin/env bash
# Validate and compile the Round-29 physical frontier without changing Python packages.
set -euo pipefail

./scripts/setup_round15.sh

PYTHON="${ROUND29_PYTHON:-$(command -v python)}"
SOURCE="checkpoints/r14_qwen3.5_short2500"
ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
KEEP_IDS="$ARTIFACT.keep_ids.json"
BIN_DIR=".work/r29/bin"
CODEC="$BIN_DIR/round29_tile_rans"

for required in "$SOURCE/config.json" "$ARTIFACT" "$KEEP_IDS" \
  data/r27_reset/gate.jsonl data/r27_reset/checkpoint.jsonl \
  data/r27_reset/termination_dev.jsonl data/traces.jsonl \
  experiments/rounds/r29_physical_frontier/progress-manifest.json; do
  [[ -e "$required" ]] || { echo "Round 29 prerequisite is missing: $required" >&2; exit 2; }
done

"$PYTHON" scripts/17_validate_artifact.py --artifact "$ARTIFACT" --keep-ids "$KEEP_IDS" \
  --expected-vocab-size 30000 --expected-recipe m3l4a8e8
command -v g++ >/dev/null || { echo "Round 29 needs g++ for the exact tile-rANS audit" >&2; exit 2; }
mkdir -p "$BIN_DIR"
g++ -O3 -std=c++17 scripts/round29_tile_rans.cpp -o "$CODEC"

temporary="$(mktemp -d)"
trap 'rm -rf "$temporary"' EXIT
"$PYTHON" -c 'import pathlib,sys; pathlib.Path(sys.argv[1]).write_bytes(bytes(range(256))*17)' "$temporary/in"
"$CODEC" encode "$temporary/in" "$temporary/coded"
"$CODEC" decode "$temporary/coded" "$temporary/out"
cmp "$temporary/in" "$temporary/out"

"$PYTHON" -m py_compile \
  src/eaimath/frontier_physical.py \
  scripts/106_build_round29_candidate.py \
  scripts/107_tile_rans_codec.py \
  scripts/108_select_round29.py \
  scripts/109_collect_round29.py
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round29.py tests/test_round28.py tests/test_pack.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
echo "Round 29 setup passed; eight physical candidates and exact tile-rANS are ready."
