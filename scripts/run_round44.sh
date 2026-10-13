#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p experiments/rounds/r44_prefix_recovery/runtime/logs
python scripts/226_run_round44.py "$@" 2>&1 | tee -a experiments/rounds/r44_prefix_recovery/runtime/logs/runner.log
