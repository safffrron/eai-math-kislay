#!/usr/bin/env bash
# Validate the existing single environment and Round-23 operational suite.
set -euo pipefail

./scripts/setup_round18.sh

PYTHON="${ROUND23_PYTHON:-$(command -v python)}"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
B_ADAPTER="checkpoints/r18/adapters/b_postq_jsd_r8"
C_R18_ARTIFACT="checkpoints/r18/artifacts/c_nested_tail.pt"
C_R16_ARTIFACT="checkpoints/r16/artifacts/c_physical_raw_seed1501.pt"
C_R16_ALLOCATION="checkpoints/r16/source/c_seed1501_allocation/block_adaptive_report.json"
C_W01_ARTIFACT="checkpoints/week01_track1_40_block64.pt"

if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round23.py tests/test_round18.py tests/test_pack.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
"$PYTHON" -m py_compile scripts/67_select_round23.py scripts/68_collect_round23.py

echo "Round 23 retained-input audit"
for required in "$SHORT_SOURCE/config.json" "$B_ARTIFACT" "$B_KEEP_IDS" \
  "$B_ADAPTER/adapter_config.json" "$C_R18_ARTIFACT" "$C_W01_ARTIFACT"; do
  if [[ ! -e "$required" ]]; then
    echo "Round 23 prerequisite is missing: $required" >&2
    exit 2
  fi
done
if [[ ! -f "$C_R16_ARTIFACT" && ! -f "$C_R16_ALLOCATION" ]]; then
  echo "Both the R16 artifact and exact R16 allocation map are missing." >&2
  exit 2
fi
mkdir -p .work/r23
"$PYTHON" scripts/55_validate_adapter_representation.py \
  --base-artifact "$B_ARTIFACT" --keep-ids "$B_KEEP_IDS" --adapter "$B_ADAPTER" \
  --ceiling-bytes 1682400000 --expected-rank 8 --out .work/r23/setup-b-r18-package.json
"$PYTHON" scripts/38_validate_block_adaptive_c.py --artifact "$C_R18_ARTIFACT" \
  --ceiling-bytes 3360000000 --expected-row-block 64 --expected-tensor-bytes 3358985472
"$PYTHON" scripts/38_validate_block_adaptive_c.py --artifact "$C_W01_ARTIFACT" \
  --ceiling-bytes 3360000000 --expected-row-block 64 --expected-tensor-bytes 3349966080
if [[ -f "$C_R16_ARTIFACT" ]]; then
  "$PYTHON" scripts/38_validate_block_adaptive_c.py --artifact "$C_R16_ARTIFACT" \
    --ceiling-bytes 3360000000 --expected-row-block 64 --expected-tensor-bytes 3349982464
  "$PYTHON" scripts/67_select_round23.py --physical-only
else
  echo "R16 compact artifact is absent; the runner will repack it from the audited allocation map."
fi
echo "Round 23 setup passed; five-contender Week-2 checkpoint suite is ready."
