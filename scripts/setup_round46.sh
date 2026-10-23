#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import importlib.metadata as md
import shutil
from eaimath import frontier46 as f
from eaimath.frontier36 import resolve_safetensor_files
for name,wanted in {'torch':'2.10.0','transformers':'5.14.1','vllm':'0.19.1'}.items():
    actual=md.version(name).split('+')[0]
    if actual!=wanted: raise SystemExit(f'{name}={actual}, expected {wanted}; no packages changed')
resolve_safetensor_files(f.SOURCE)
required=list(f.RETAINED.values())
required += [f.PREVIOUS_DATA/n for n in ('dev.jsonl','main.jsonl','gsm.jsonl','contest.jsonl',
    'validation.jsonl','reference.jsonl','repair_b.jsonl','repair_c.jsonl','anchors_b.jsonl','anchors_c.jsonl')]
missing=[str(p) for p in required if not p.is_file()]
if missing: raise SystemExit('R46 retained inputs missing:\n'+'\n'.join(missing))
if shutil.disk_usage('.').free<70_000_000_000: raise SystemExit('R46 needs 70 GB temporary free space; no previous model auto-deleted')
print('R46 retained inputs checked. Existing eai unchanged; no new model downloads.')
PY
python scripts/240_smoke_round46.py
