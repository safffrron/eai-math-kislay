#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import importlib.metadata as md
import shutil
from pathlib import Path
from eaimath.frontier42 import SOURCE,RETAINED,R13,sha
from eaimath.frontier36 import resolve_safetensor_files
for name,wanted in {'torch':'2.10.0','transformers':'5.14.1','vllm':'0.19.1'}.items():
    actual=md.version(name).split('+')[0]
    if actual!=wanted:raise SystemExit(f'{name}={actual}; expected existing eai {wanted}. No package upgrades performed.')
resolve_safetensor_files(SOURCE)
required=[*RETAINED.values(),R13,Path('data/r38/source-revisions.json'),Path('data/r40/main.jsonl')]
missing=[str(p) for p in required if not p.is_file()]
if missing:raise SystemExit('R42 retained inputs missing:\n'+'\n'.join(missing))
for name,expected in {'a_parent':'4c615ff1e0c0bcc37d6ac1c7910f365351494784844113d5b138bb8d51e264be',
                      'b_parent':'c188ad0e9ab98647539ad2dfdea28dacf3830d3e2cfbfd4aab379ab8317d3fce'}.items():
    if sha(RETAINED[name])!=expected:raise SystemExit(f'{name} differs from reviewed source; no silent substitution.')
if sha(R13)!='2b63ba3af765f54baf78536c0b46b4a8ccf9f6ac2b294001b7653e9069410091':raise SystemExit('R13 source differs')
if shutil.disk_usage('.').free<350_000_000_000:raise SystemExit('R42 needs350GB temporary free space. Old candidates are not automatically deleted.')
print('R42 retained sources and existing eai verified. No dependency/environment changes.')
PY
python scripts/207_smoke_round42.py
