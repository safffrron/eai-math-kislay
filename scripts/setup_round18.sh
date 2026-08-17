#!/usr/bin/env bash
# Round 18 adds no package: validate PEFT plus all new checkpoint-round code.
set -euo pipefail

./scripts/setup_round15.sh

PYTHON="${ROUND18_PYTHON:-$(command -v python)}"
"$PYTHON" - <<'PY'
import peft, safetensors, torch
print(f"Round 18 dependencies: torch={torch.__version__}; peft={peft.__version__}; safetensors={safetensors.__version__}")
PY
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round18.py tests/test_round17.py tests/test_pack.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
"$PYTHON" -m py_compile \
  scripts/33_build_block_adaptive_c.py \
  scripts/51_capture_fisher_sensitivity.py \
  scripts/53_cache_teacher_topk.py \
  scripts/54_distill_quantized_adapter.py \
  scripts/55_validate_adapter_representation.py \
  scripts/56_apply_adapter.py \
  scripts/57_collect_round18.py
echo "Round 18 setup passed; 8-arm checkpoint suite is ready."
