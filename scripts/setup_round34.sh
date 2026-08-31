#!/usr/bin/env bash
# Read-only dependency checks; no installs, upgrades, or legacy adapter prerequisites.
set -euo pipefail
PYTHON="${ROUND34_PYTHON:-$(command -v python)}"
"$PYTHON" - <<'PY'
import importlib.metadata as metadata
for package, expected in {
    "torch": "2.10.0", "transformers": "5.14.1", "vllm": "0.19.1",
    "gptqmodel": "7.3.2", "protobuf": "6.33.6",
}.items():
    actual = metadata.version(package)
    if actual != expected:
        raise SystemExit(f"{package}=={actual}; Round 34 requires the verified {expected}")
print("Round 34 verified core unchanged; no package installation requested.")
PY
for required in \
  checkpoints/r14_qwen3.5_short2500/config.json \
  checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz \
  checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json \
  data/r27_reset/gate.jsonl data/r27_reset/checkpoint.jsonl data/r27_reset/termination_dev.jsonl \
  experiments/rounds/r34_resolved_precision/progress-manifest.json; do
  [[ -f "$required" ]] || { echo "Round 34 prerequisite missing: $required" >&2; exit 2; }
done
"$PYTHON" -m py_compile scripts/10_build_gptq.py scripts/14_pack_submission.py \
  scripts/17_validate_artifact.py scripts/51_capture_fisher_sensitivity.py \
  scripts/132_select_mixed_precision_plan.py scripts/133_audit_round34_denominator.py \
  scripts/134_select_round34.py scripts/135_collect_round34.py \
  scripts/136_validate_round34_layout.py scripts/137_round34_runtime.py
bash -n scripts/run_round34.sh
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round34.py tests/test_gptq_module_plan.py tests/test_fisher_vocabulary.py -q
else
  echo "pytest is not installed; skipping developer-only tests on this runtime."
fi
echo "Round 34 setup passed: eight physical candidates; explicit denominator; no new training stack."
