#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import importlib.metadata as md
import shutil
from pathlib import Path
from eaimath.frontier41 import SOURCE,RETAINED,A_PARENT,B_PARENT,sha
from eaimath.frontier36 import resolve_safetensor_files
for name,wanted in {'torch':'2.10.0','transformers':'5.14.1','vllm':'0.19.1','peft':'0.18.0'}.items():
    actual=md.version(name).split('+')[0]
    if actual!=wanted:raise SystemExit(f'{name}={actual}; expected existing eai {wanted}. No automatic upgrades.')
resolve_safetensor_files(SOURCE)
required=[*RETAINED.values(),Path('data/r38/source-revisions.json'),Path('data/r40/audit300.jsonl'),Path('data/r40/main.jsonl')]
missing=[str(p) for p in required if not p.is_file()]
if missing:raise SystemExit('R41 retained inputs missing:\n'+'\n'.join(missing))
if sha(B_PARENT)!='c188ad0e9ab98647539ad2dfdea28dacf3830d3e2cfbfd4aab379ab8317d3fce':
    raise SystemExit('Week5 protect-down parent differs from the verified physical artifact; no substitution.')
if sha(A_PARENT)!='4c615ff1e0c0bcc37d6ac1c7910f365351494784844113d5b138bb8d51e264be':
    raise SystemExit('R40 solution-CE parent differs from the recorded artifact; no substitution.')
if shutil.disk_usage('.').free<220_000_000_000:raise SystemExit('R41 needs220GB temporary free disk; prior artifacts are never automatically deleted.')
print('R41 retained sources and existing eai checked. No package/environment changes.')
PY
python scripts/199_smoke_round41.py
