#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p experiments/rounds/r40_assignment_data_frontier/runtime/logs
python scripts/180_run_round40.py "$@" 2>&1 | tee -a experiments/rounds/r40_assignment_data_frontier/runtime/logs/runner.log
