#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p experiments/rounds/r39_horizon_residual/runtime/logs
python scripts/173_run_round39.py "$@" 2>&1 | tee -a experiments/rounds/r39_horizon_residual/runtime/logs/runner.log
