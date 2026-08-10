#!/usr/bin/env bash
# Fetch the exact official GSQ source revision audited for Round 11. This does
# not create an environment or install/upgrade any package in the active one.
set -euo pipefail

GSQ_DIR="${ROUND11_GSQ_DIR:-.round11/GSQ}"
GSQ_COMMIT="03fc16484c369e3127225615d5e03e8d3a6043e3"

mkdir -p "$(dirname "$GSQ_DIR")"
if [[ ! -e "$GSQ_DIR/.git" ]]; then
  git clone https://github.com/IST-DASLab/GSQ.git "$GSQ_DIR"
fi
if [[ ! -d "$GSQ_DIR/.git" ]]; then
  echo "ABORT: $GSQ_DIR exists but is not a GSQ git checkout." >&2
  exit 1
fi

git -C "$GSQ_DIR" fetch origin "$GSQ_COMMIT"
git -C "$GSQ_DIR" checkout --detach "$GSQ_COMMIT"

echo "Round 11 GSQ source ready: $GSQ_DIR"
echo "Pinned revision: $(git -C "$GSQ_DIR" rev-parse HEAD)"
echo "The active Python environment was not modified."
