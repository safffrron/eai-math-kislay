#!/usr/bin/env bash
# Pin external research sources without installing them into the verified env.
set -euo pipefail

./scripts/setup_round18.sh

PYTHON="${ROUND24_PYTHON:-$(command -v python)}"
SOURCE_ROOT=".work/r24/sources"
mkdir -p "$SOURCE_ROOT"

checkout_pinned() {
  local name="$1" url="$2" commit="$3" path="$SOURCE_ROOT/$name"
  if [[ -d "$path/.git" ]]; then
    local actual
    actual="$(git -C "$path" rev-parse HEAD)"
    if [[ "$actual" != "$commit" ]]; then
      echo "ABORT: $name exists at $actual, expected $commit" >&2
      echo "Move only this stale cache aside, then rerun setup; it will not be overwritten." >&2
      exit 2
    fi
    echo "[source] $name already pinned at ${commit:0:12}"
    return
  fi
  if [[ -e "$path" ]]; then
    echo "ABORT: non-git source path already exists: $path" >&2
    exit 2
  fi
  mkdir -p "$path"
  git -C "$path" init -q
  git -C "$path" remote add origin "$url"
  git -C "$path" fetch -q --depth 1 origin "$commit"
  git -C "$path" checkout -q --detach FETCH_HEAD
  [[ "$(git -C "$path" rev-parse HEAD)" == "$commit" ]] || {
    echo "ABORT: failed to pin $name" >&2; exit 2;
  }
  echo "[source] pinned $name at ${commit:0:12}"
}

checkout_pinned twla https://github.com/Kishon-zzx/TWLA.git \
  805cbb9887c66fb894f88935e2bcfd5399f384a5
checkout_pinned nanoquant https://github.com/SamsungLabs/NanoQuant.git \
  a9e0a430881ff80d83b622c3129e330dc33c04f5
checkout_pinned kronq https://github.com/Intelligent-Computing-Lab-Panda/KronQ.git \
  c1f84d2f556a2906bd8ac8e0faebe42a9faaf10b
checkout_pinned quip_sharp https://github.com/Cornell-RelaxML/quip-sharp.git \
  1d8f873e9a2a8b86b12bb1064c312c5689b77d98

if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest tests/test_round24.py tests/test_round23.py tests/test_pack.py -q
else
  echo "pytest is not installed; skipping developer-only unit tests on this runtime."
fi
"$PYTHON" -m py_compile \
  scripts/73_capture_round24_fields.py \
  scripts/74_audit_round24_sources.py \
  scripts/75_probe_round24_family.py \
  scripts/76_select_round24.py \
  scripts/77_build_round24_candidate.py \
  scripts/78_collect_round24.py

mkdir -p experiments/rounds/r24_frontier_closure
"$PYTHON" scripts/74_audit_round24_sources.py \
  --source-root "$SOURCE_ROOT" \
  --out experiments/rounds/r24_frontier_closure/live-source-audit.json

echo "Round 24 setup passed; foreign sources are pinned but not installed."
