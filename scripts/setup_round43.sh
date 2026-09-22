#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import importlib.metadata as md
import shutil
from pathlib import Path
from eaimath.frontier43 import *
from eaimath.frontier36 import resolve_safetensor_files
for name,wanted in {'torch':'2.10.0','transformers':'5.14.1','vllm':'0.19.1'}.items():
    actual=md.version(name).split('+')[0]
    if actual!=wanted:raise SystemExit(f'{name}={actual}; expected existing eai {wanted}. No upgrades performed.')
resolve_safetensor_files(SOURCE)
required=[*RETAINED.values(),R13,Path('checkpoints/r42/packages/x_gdn/model.safetensors'),
    Path('experiments/rounds/r42_constraint_codes/runtime/package_b_whole_weight.json')]
required += [Path('data/r42')/n for n in ('natural_train.jsonl','natural_val.jsonl','dev128.jsonl','main.jsonl','formal_holdout.jsonl','audit256.jsonl')]
missing=[str(p) for p in required if not p.is_file()]
if missing:raise SystemExit('R43 retained inputs missing:\n'+'\n'.join(missing))
if len(list(Path('experiments/rounds/r42_constraint_codes/runtime/budget-options').glob('*.json')))!=96:
    raise SystemExit('Retain all96 R42 budget-option receipts; do not regenerate different costs.')
if shutil.disk_usage('.').free<220_000_000_000:raise SystemExit('R43 needs220GB temporary free space. No old candidates automatically deleted.')
print('R43 existing eai, retained packages/data and disk checked. No environment changes.')
PY
python scripts/216_smoke_round43.py
