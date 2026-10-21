#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import importlib.metadata as md
import shutil
from pathlib import Path
from eaimath import frontier45 as f
from eaimath.frontier36 import resolve_safetensor_files
for name,wanted in {'torch':'2.10.0','transformers':'5.14.1','vllm':'0.19.1'}.items():
    actual=md.version(name).split('+')[0]
    if actual!=wanted:raise SystemExit(f'{name}={actual}, expected {wanted}; no packages changed')
resolve_safetensor_files(f.SOURCE)
required=[*f.PARENTS.values(),f.R44_B,f.C6_SHORT,Path('data/r42/natural_train.jsonl'),Path('data/r42/natural_val.jsonl')]
required += [Path('data/r44')/(p+'.jsonl') for p in ('dev','main','gsm','contest')]
missing=[str(p) for p in required if not p.is_file()]
if missing:raise SystemExit('R45 retained inputs missing:\n'+'\n'.join(missing))
if shutil.disk_usage('.').free<80_000_000_000:raise SystemExit('R45 needs80GB free; no previous models auto-deleted')
print('R45 retained inputs checked. Existing eai unchanged. Original Qwen snapshot resolved once during source stage.')
PY
python scripts/234_smoke_round45.py
