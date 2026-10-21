#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p experiments/rounds/r45_verified_repair/runtime/logs
python scripts/232_run_round45.py "$@" 2>&1 | tee -a experiments/rounds/r45_verified_repair/runtime/logs/runner.log
