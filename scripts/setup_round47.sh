#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import importlib.metadata as md
import shutil
from eaimath import frontier47 as f
from eaimath.frontier36 import resolve_safetensor_files
for name,wanted in {'torch':'2.10.0','transformers':'5.14.1','vllm':'0.19.1'}.items():
    actual=md.version(name).split('+')[0]
    if actual!=wanted:raise SystemExit(f'{name}={actual}; expected {wanted}. No packages changed.')
resolve_safetensor_files(f.SOURCE)
required=list(f.RETAINED.values())+[f.PREVIOUS_DATA/(n+'.jsonl') for n in ('dev','main','gsm','contest')]
missing=[str(p) for p in required if not p.is_file()]
if missing:raise SystemExit('Missing retained R47 inputs:\n'+'\n'.join(missing))
if shutil.disk_usage('.').free<110_000_000_000:raise SystemExit('R47 needs110GB temporary free space for12exports and bounded restores; no old model automatically removed.')
print('R47 retained inputs checked. Existing eai unchanged. First data setup downloads two public TRAIN datasets, not new models.')
PY
python scripts/248_smoke_round47.py
