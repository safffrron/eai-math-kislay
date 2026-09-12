#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import importlib.metadata as md
from pathlib import Path
from eaimath.frontier40 import SOURCE,XGDN,A_PARENT
from eaimath.frontier36 import resolve_safetensor_files
for name,wanted in {'torch':'2.10.0','transformers':'5.14.1','vllm':'0.19.1','peft':'0.18.0'}.items():
    actual=md.version(name).split('+')[0]
    if actual!=wanted:raise SystemExit(f'{name}={actual}, expected existing eai {wanted}; do not upgrade')
resolve_safetensor_files(SOURCE)
required=[A_PARENT,XGDN,Path(str(XGDN)+'.keep_ids.json'),
    Path('checkpoints/r39/artifacts/a_short_kd.pt'),Path('checkpoints/r39/artifacts/a_long_answer.pt'),
    Path('checkpoints/r39/adapters/full/adapter_model.safetensors'),Path('checkpoints/r39/adapters/full/adapter_config.json'),
    Path('data/r38/source-revisions.json'),Path('data/r39/a_train.jsonl'),
    Path('data/r39/gate.jsonl'),Path('data/r39/dev.jsonl'),Path('data/r39/main.jsonl'),
    Path('experiments/rounds/r38_learned_representation/runtime/student_rollouts/generations.jsonl')]
missing=[str(p) for p in required if not p.is_file()]
if missing:raise SystemExit('R40 retained inputs missing; no blind retraining:\n'+'\n'.join(missing))
if not list(Path('experiments/rounds/r39_horizon_residual/runtime/repairs').glob('*.json')):
    raise SystemExit('R39 retained teacher attempts missing')
import shutil
if shutil.disk_usage('.').free<180_000_000_000:raise SystemExit('R40 requires180GB temporary free disk; no automatic prior-round deletion')
print('R40 existing eai and retained inputs checked. No environment/package changes.')
PY
python scripts/182_smoke_round40.py
