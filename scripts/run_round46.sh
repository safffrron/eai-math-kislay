#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p experiments/rounds/r46_verified_continuations/runtime/logs
python scripts/238_run_round46.py "$@" 2>&1 | tee -a experiments/rounds/r46_verified_continuations/runtime/logs/runner.log
