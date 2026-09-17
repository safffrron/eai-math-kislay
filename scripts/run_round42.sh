#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p experiments/rounds/r42_constraint_codes/runtime/logs
python scripts/205_run_round42.py "$@" 2>&1 | tee -a experiments/rounds/r42_constraint_codes/runtime/logs/runner.log
