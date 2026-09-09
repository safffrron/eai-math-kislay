#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import importlib.metadata as md
import json
from pathlib import Path
from eaimath.frontier38 import SOURCE, R13, R34, XGDN
from eaimath.frontier36 import resolve_safetensor_files
for name, wanted in {"torch":"2.10.0", "transformers":"5.14.1", "vllm":"0.19.1", "peft":"0.18.0"}.items():
    actual = md.version(name).split("+")[0]
    if actual != wanted:
        raise SystemExit(f"{name}={actual}; use the existing verified eai environment ({wanted}); no upgrade requested")
for path in (R13, R34, XGDN, Path(str(XGDN)+".keep_ids.json"), Path(str(R34)+".keep_ids.json"),
             Path("data/r27_reset/gate.jsonl"), Path("data/r27_reset/checkpoint.jsonl")):
    if not path.is_file():
        raise SystemExit(f"R38 retained input missing: {path}")
resolve_safetensor_files(SOURCE)
from eaimath.vllm_backend import build_sampling_params
build_sampling_params(max_new_tokens=32768, temperature=1., top_p=1., top_k=-1,
                     presence_penalty=0., repetition_penalty=1., seed=3805,
                     allowed_token_ids=[1,2], stop_token_ids=[248044,248046])
print("R38 retained input and generation API smoke passed; verified environment unchanged")
PY
python scripts/167_smoke_round38.py
echo "Round 38 ready: actual-weight A learning, distinct-problem B repair, fresh audit; 92% vLLM memory."
