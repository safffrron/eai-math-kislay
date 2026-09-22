#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p experiments/rounds/r43_accepted_discrete/runtime/logs
python scripts/214_run_round43.py "$@" 2>&1 | tee -a experiments/rounds/r43_accepted_discrete/runtime/logs/runner.log
