#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p experiments/rounds/r41_solution_transfer/runtime/logs
python scripts/197_run_round41.py "$@" 2>&1 | tee -a experiments/rounds/r41_solution_transfer/runtime/logs/runner.log
