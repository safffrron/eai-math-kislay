#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${ROUND35_PYTHON:-python}"
"$PYTHON" - <<'PY'
import importlib.metadata as m
for name, expected in {"torch":"2.10.0", "transformers":"5.14.1", "vllm":"0.19.1", "gptqmodel":"7.3.2", "protobuf":"6.33.6", "peft":"0.18.0"}.items():
    actual=m.version(name)
    if actual != expected:
        raise SystemExit(f"{name}={actual}, expected verified {expected}; refusing environment drift")
print("Round 35 verified core unchanged.")
PY
if [[ "${1:-}" != --check-only ]]; then
  "$PYTHON" -m pip install --no-deps --require-hashes -r configs/round35-autoround.txt
fi
"$PYTHON" - <<'PY'
import importlib.metadata as m
from pathlib import Path
from auto_round import AutoRound
from eaimath.peft_compat import prepare_dense_lora_dispatch
import torch
from peft import LoraConfig, get_peft_model
assert m.version("auto-round") == "0.14.2"
model=torch.nn.Sequential(torch.nn.Linear(16,16,bias=False))
prepare_dense_lora_dispatch(model)
adapted=get_peft_model(model,LoraConfig(r=2,lora_alpha=2,target_modules=["0"]))
assert adapted(torch.ones(1,16)).shape == (1,16)
for p in ["checkpoints/r34/artifacts/mlp4_v24k.ptz", "checkpoints/r34/artifacts/mlp4_v24k.ptz.keep_ids.json", "checkpoints/r14_qwen3.5_short2500/config.json", "checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz", "data/r27_reset/gate.jsonl", "data/r27_reset/checkpoint.jsonl", "data/r27_reset/termination_dev.jsonl"]:
    if not Path(p).is_file(): raise SystemExit(f"required retained file missing: {p}")
print("Pinned AutoRound import and real PEFT adapter dispatch: PASS")
PY
"$PYTHON" -m py_compile scripts/139_prepare_round35.py scripts/140_build_round35.py scripts/141_capture_round35.py scripts/142_fit_round35.py scripts/143_collect_round35.py scripts/144_run_round35.py scripts/145_smoke_round35.py src/eaimath/frontier35.py
# --check-only skips installation, NOT behavioral checks. The runner invokes
# this mode on every start/resume, so a failed standalone setup cannot be
# bypassed by the next shell command. No weights or experiment settings change.
OMP_NUM_THREADS=4 "$PYTHON" scripts/145_smoke_round35.py --qwen35 --iters 0 --tokenizer checkpoints/r14_qwen3.5_short2500
OMP_NUM_THREADS=4 "$PYTHON" scripts/145_smoke_round35.py --qwen35 --iters 2
bash -n scripts/run_round35.sh
if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round35.py tests/test_round35_runtime.py -q
fi
echo "Round 35 setup passed: 9 challengers + 2 controls; no core upgrades; vLLM 92%."
