#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES= python scripts/271_prepare_round51.py cpu "$@"
