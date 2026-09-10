#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import importlib.metadata as md
import json
from pathlib import Path
from eaimath.frontier39 import SOURCE, XGDN, R34, A_PARENT, OLD
from eaimath.frontier36 import resolve_safetensor_files
for name,wanted in {'torch':'2.10.0','transformers':'5.14.1','vllm':'0.19.1','peft':'0.18.0'}.items():
    actual=md.version(name).split('+')[0]
    if actual!=wanted:
        raise SystemExit(f'{name}={actual}, expected existing eai {wanted}; no dependency upgrade requested')
resolve_safetensor_files(SOURCE)
required=[A_PARENT,XGDN,R34,Path(str(XGDN)+'.keep_ids.json'),Path(str(R34)+'.keep_ids.json'),
          OLD/'student_rollouts/generations.jsonl',Path('data/r38/a_train512.jsonl'),Path('data/r38/a_val64.jsonl'),
          Path('data/r38/source-revisions.json'),Path('data/r38/omni_dev100.jsonl'),
          Path('data/r27_reset/gate.jsonl'),Path('data/r27_reset/checkpoint.jsonl')]
missing=[str(p) for p in required if not p.is_file()]
if missing:
    raise SystemExit('R39 retained inputs missing (do not rerun R38 blindly):\n'+'\n'.join(missing))
from eaimath.vllm_backend import build_sampling_params
build_sampling_params(max_new_tokens=32768,temperature=1.,top_p=1.,top_k=-1,presence_penalty=0.,
                      repetition_penalty=1.,seed=3905,allowed_token_ids=[1,2],stop_token_ids=[248044,248046])
print('R39 inputs and existing environment verified; no new environments or package changes.')
PY
python scripts/175_smoke_round39.py
echo "R39 ready: four A arms, up to two B arms, diagnostic verifier audit, physical evaluations; vLLM uses 92%."
