#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p experiments/rounds/r38_learned_representation/runtime/logs
python scripts/165_run_round38.py "$@" 2>&1 | tee -a experiments/rounds/r38_learned_representation/runtime/logs/runner.log
