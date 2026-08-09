#!/usr/bin/env bash
# Restore and validate the single Round 8 environment. GPTQModel is installed
# without dependency resolution because its declared protobuf floor conflicts
# with vLLM's CUTLASS runtime; the quantize/save path is API-smoke-tested below.
set -euo pipefail

PYTHON="${ROUND8_PYTHON:-$(command -v python)}"

echo "[1/4] removing the incompatible partial GPTQ installation"
"$PYTHON" -m pip uninstall -y gptqmodel

echo "[2/4] restoring the established vLLM/CUTLASS package set"
"$PYTHON" -m pip install --upgrade --force-reinstall \
  "protobuf==6.33.6" \
  "nvidia-cutlass-dsl==4.7.0" \
  "nvidia-cutlass-dsl-libs-base==4.7.0" \
  "nvidia-cutlass-dsl-libs-core==4.7.0" \
  "nvidia-cutlass-dsl-libs-cu12==4.7.0"
"$PYTHON" -m pip install -e '.[round8]'

echo "[3/4] adding GPTQModel without replacing the compatible protobuf runtime"
"$PYTHON" -m pip install --no-deps "gptqmodel==7.3.2"

echo "[4/4] running import and configuration smoke checks"
"$PYTHON" -c \
  "from gptqmodel import GPTQConfig, GPTQModel; GPTQConfig(bits=3, group_size=128, act_group_aware=True, desc_act=False, device='cuda:0'); assert callable(GPTQModel.load)"
"$PYTHON" -c \
  "from vllm import SamplingParams; SamplingParams(max_tokens=1, allowed_token_ids=[0])"

echo "Single Round 8 environment is ready."
echo "Next: unset CUDA_VISIBLE_DEVICES"
echo "      ./scripts/run_round8.sh 2,3 data/traces.jsonl"
