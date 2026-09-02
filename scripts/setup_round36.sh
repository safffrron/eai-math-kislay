#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${ROUND36_PYTHON:-python}"
"$PYTHON" - <<'PY'
import importlib.metadata as m
import json
import sys
from pathlib import Path
sys.path.insert(0, "src")
from eaimath.frontier36 import resolve_safetensor_files
expected={"torch":"2.10.0","transformers":"5.14.1","vllm":"0.19.1","gptqmodel":"7.3.2","protobuf":"6.33.6"}
for name,want in expected.items():
    got=m.version(name)
    if got != want: raise SystemExit(f"{name}={got}, expected verified {want}")
required=["checkpoints/r34/artifacts/mlp4_v24k.ptz","checkpoints/r35/artifacts/ar_200.ptz",
          "checkpoints/r35/fields/teacher/complete.json","checkpoints/r35/fields/teacher/metadata.json",
          "checkpoints/r34/artifacts/mlp4_v24k.ptz.keep_ids.json",
          "checkpoints/r35/artifacts/ar_200.ptz.keep_ids.json",
          "data/r27_reset/gate.jsonl","data/r27_reset/checkpoint.jsonl",
          "data/r27_reset/legacy_holdout_dev.jsonl","data/traces.jsonl"]
missing=[p for p in required if not Path(p).is_file()]
if missing: raise SystemExit("Round 36 retained inputs missing:\n  " + "\n  ".join(missing))
try:
    source_files=resolve_safetensor_files(Path("checkpoints/r14_qwen3.5_short2500"))
except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
    raise SystemExit(f"Round 36 source checkpoint invalid: {exc}") from exc
print(f"Round 36 source checkpoint: {len(source_files)} safetensors file(s)")
sizes={"checkpoints/r34/artifacts/mlp4_v24k.ptz":1776135539}
for path,want in sizes.items():
    if Path(path).stat().st_size != want: raise SystemExit(f"retained artifact size changed: {path}")
capture=json.loads(Path("checkpoints/r35/fields/teacher/complete.json").read_text())
metadata=json.loads(Path("checkpoints/r35/fields/teacher/metadata.json").read_text())
if capture.get("positions") != 2304 or len(capture.get("modules",{})) != 168 or len(metadata) != 2304:
    raise SystemExit("R35 teacher capture does not match completed 2304-position/168-module contract")
field_root=Path("checkpoints/r35/fields/teacher")
missing_fields=[name for name in capture["modules"].values() if not (field_root/name).is_file()]
if missing_fields: raise SystemExit(f"R35 teacher capture is incomplete: {len(missing_fields)} module files absent")
print("Round 36 verified environment and retained frontier inputs: PASS")
PY
"$PYTHON" -m py_compile src/eaimath/frontier36.py scripts/146_build_round36.py scripts/147_prepare_round36.py scripts/148_collect_round36.py scripts/149_run_round36.py scripts/150_smoke_round36.py
"$PYTHON" scripts/150_smoke_round36.py
bash -n scripts/run_round36.sh scripts/setup_round36.sh
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round36.py -q
else
  echo "pytest is not installed; smoke checks still passed"
fi
echo "Round 36 setup passed: 8 graft challengers, 3 policy probes, fresh 398-problem hard audit; vLLM 92%."
