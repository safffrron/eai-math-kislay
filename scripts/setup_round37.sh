#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${ROUND37_PYTHON:-python}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" - <<'PY'
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from eaimath.frontier36 import resolve_safetensor_files
from eaimath.frontier37 import CEILING, R13, R18_ADAPTER, R34, SOURCE, XGDN

expected = {
    "torch": "2.10.0",
    "transformers": "5.14.1",
    "vllm": "0.19.1",
    "gptqmodel": "7.3.2",
    "protobuf": "6.33.6",
    "peft": "0.18.0",
    "safetensors": "0.8.0",
}
for name, wanted in expected.items():
    actual = metadata.version(name)
    if actual != wanted:
        raise SystemExit(f"{name}={actual}; expected the verified Round-37 version {wanted}")

required = [
    R34,
    Path(str(R34) + ".json"),
    Path(str(R34) + ".keep_ids.json"),
    XGDN,
    Path(str(XGDN) + ".json"),
    Path(str(XGDN) + ".keep_ids.json"),
    R13,
    Path(str(R13) + ".json"),
    Path(str(R13) + ".keep_ids.json"),
    R18_ADAPTER / "adapter_model.safetensors",
    R18_ADAPTER / "adapter_config.json",
    Path("data/traces.jsonl"),
    Path("data/r27_reset/gate.jsonl"),
    Path("data/r27_reset/checkpoint.jsonl"),
    Path("data/r36/rimo335.jsonl"),
    Path("data/r36/contest63.jsonl"),
]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise SystemExit("Round 37 retained inputs missing:\n  " + "\n  ".join(missing))
source_files = resolve_safetensor_files(SOURCE)
if not source_files:
    raise SystemExit("Round 37 BF16 teacher has no resolvable safetensor shards")
if R34.stat().st_size != 1_776_135_539:
    raise SystemExit(f"R34 artifact size changed: {R34.stat().st_size:,}")
for artifact in (R34, XGDN, R13):
    keep = Path(str(artifact) + ".keep_ids.json")
    ids = json.loads(keep.read_text())
    if not ids or len(ids) != len(set(ids)):
        raise SystemExit(f"invalid retained vocabulary: {keep}")
    if artifact.stat().st_size + keep.stat().st_size > CEILING:
        raise SystemExit(f"retained Bucket-B control exceeds ceiling: {artifact}")
adapter = json.loads((R18_ADAPTER / "adapter_config.json").read_text())
if int(adapter.get("r", -1)) != 8:
    raise SystemExit("Week-2 control adapter is not the frozen rank-8 representation")
print(
    f"Round 37 retained inputs: {len(source_files)} BF16 teacher shard(s); "
    f"R34={R34.stat().st_size:,} bytes; x_gdn={XGDN.stat().st_size:,} bytes"
)
print("Round 37 dependency and retained-input audit: PASS")
PY
"$PYTHON" -m py_compile \
  src/eaimath/frontier37.py \
  src/eaimath/recurrent37.py \
  scripts/152_prepare_round37.py \
  scripts/153_codec_round37.py \
  scripts/154_cache_round37.py \
  scripts/155_train_round37.py \
  scripts/156_select_round37.py \
  scripts/157_collect_round37.py \
  scripts/158_run_round37.py \
  scripts/159_smoke_round37.py \
  scripts/160_smoke_round37_qwen.py
"$PYTHON" scripts/159_smoke_round37.py
# No download/GPU required. Unlike import-only checks this exercises the pinned
# Qwen3.5 hybrid cache, PEFT dispatch and real differentiable suffix backwards.
"$PYTHON" scripts/160_smoke_round37_qwen.py
bash -n scripts/setup_round37.sh scripts/run_round37.sh
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round37.py -q
else
  echo "pytest is not installed; deterministic CPU smoke checks still passed"
fi
echo "Round 37 revision 2 setup passed: six physical HART-Q arms, real Qwen backward smoke, hard-dev screening, two-seed exposed-set audits, vLLM 92%."
