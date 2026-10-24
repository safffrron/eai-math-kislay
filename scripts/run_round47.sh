#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p experiments/rounds/r47_outcome_learning/runtime/logs
python scripts/245_run_round47.py "$@" 2>&1 | tee -a experiments/rounds/r47_outcome_learning/runtime/logs/runner.log
