#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import importlib.metadata as md
import json
import shutil
from pathlib import Path
from eaimath import frontier44 as f
from eaimath.frontier36 import resolve_safetensor_files
for name,wanted in {'torch':'2.10.0','transformers':'5.14.1','vllm':'0.19.1'}.items():
    actual=md.version(name).split('+')[0]
    if actual!=wanted:raise SystemExit(f'{name}={actual}, expected {wanted}; no environment changes performed')
resolve_safetensor_files(f.SOURCE)
required=[*f.PARENTS.values(),Path('data/r42/natural_train.jsonl'),Path('data/r42/natural_val.jsonl')]
required += [Path('data/r43')/name for name in ('dev128.jsonl','main.jsonl','gsm.jsonl','formal.jsonl')]
missing=[str(p) for p in required if not p.is_file()]
if missing:raise SystemExit('R44 inputs missing:\n'+'\n'.join(missing))
selected=json.loads(Path('submissions/midsem/selection.json').read_text())
for band,path in f.PARENTS.items():
    row=selected[str(f.TARGETS[band])]
    expected=row.get('sha256') if band!='c' else 'b87eb09f25996dd69b455ab52a00a6a494aed03d75e7905106366cacff922c68'
    if f.sha(path)!=expected:raise SystemExit(f'Parent changed: {path}')
if shutil.disk_usage('.').free<160_000_000_000:raise SystemExit('R44 needs160GB free temporary workspace; no old models auto-deleted')
print('R44 retained A/B/C and existing eai checked. No package installation or research-stack upgrade.')
PY
python scripts/229_smoke_round44.py
