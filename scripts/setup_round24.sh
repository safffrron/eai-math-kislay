#!/usr/bin/env bash
# Pin external research sources without installing them into the verified env.
set -euo pipefail

./scripts/setup_round18.sh

PYTHON="${ROUND24_PYTHON:-$(command -v python)}"
SOURCE_ROOT=".work/r24/sources"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
B_ADAPTER="checkpoints/r18/adapters/b_postq_jsd_r8"
C_ARTIFACT="checkpoints/r18/artifacts/c_nested_tail.pt"
FISHER="checkpoints/r17/sensitivity/fisher_seed1701.pt"
mkdir -p "$SOURCE_ROOT"

checkout_pinned() {
  local name="$1" url="$2" commit="$3"
  local path="$SOURCE_ROOT/$name"
  local temporary="$SOURCE_ROOT/.${name}-${commit:0:12}.incomplete"
  if [[ -d "$path/.git" ]]; then
    local actual
    actual="$(git -C "$path" rev-parse HEAD 2>/dev/null || true)"
    if [[ "$actual" != "$commit" ]]; then
      echo "[source] replacing incomplete/stale generated cache for $name"
      "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); assert ".work/r24/sources" in p.as_posix(); shutil.rmtree(p)' "$path"
    else
      echo "[source] $name already pinned at ${commit:0:12}"
      return
    fi
  fi
  if [[ -e "$path" ]]; then
    echo "ABORT: non-git source path already exists: $path" >&2
    exit 2
  fi
  if [[ -e "$temporary" ]]; then
    "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); assert ".work/r24/sources" in p.as_posix(); shutil.rmtree(p)' "$temporary"
  fi
  mkdir -p "$temporary"
  git -C "$temporary" init -q
  git -C "$temporary" remote add origin "$url"
  git -C "$temporary" fetch -q --depth 1 origin "$commit"
  git -C "$temporary" checkout -q --detach FETCH_HEAD
  [[ "$(git -C "$temporary" rev-parse HEAD)" == "$commit" ]] || {
    echo "ABORT: failed to pin $name" >&2; exit 2;
  }
  mv "$temporary" "$path"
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

echo "Round 24 retained-input audit"
for required in "$SHORT_SOURCE/config.json" "$B_ARTIFACT" "$B_KEEP_IDS" \
  "$B_ADAPTER/adapter_config.json" "$C_ARTIFACT"; do
  [[ -e "$required" ]] || { echo "Round 24 prerequisite is missing: $required" >&2; exit 2; }
done
mkdir -p .work/r24
"$PYTHON" scripts/17_validate_artifact.py \
  --artifact "$B_ARTIFACT" --keep-ids "$B_KEEP_IDS" \
  --expected-vocab-size 30000 --expected-recipe m3l4a8e8
"$PYTHON" scripts/55_validate_adapter_representation.py \
  --base-artifact "$B_ARTIFACT" --keep-ids "$B_KEEP_IDS" --adapter "$B_ADAPTER" \
  --ceiling-bytes 1682400000 --expected-rank 8 \
  --out .work/r24/setup-b-r18-package.json
"$PYTHON" scripts/38_validate_block_adaptive_c.py \
  --artifact "$C_ARTIFACT" --ceiling-bytes 3360000000 \
  --expected-row-block 64 --expected-tensor-bytes 3358985472
if [[ -f "$FISHER" ]]; then
  "$PYTHON" -c 'import sys,torch; p=torch.load(sys.argv[1], map_location="cpu", weights_only=False); required={"second_moments","output_grad_second_moments"}; raise SystemExit(0 if p.get("format")=="eaimath-fisher-sensitivity-v1" and required<=p.keys() else "invalid retained Fisher cache")' "$FISHER"
  echo "retained Fisher cache: valid"
else
  echo "retained Fisher cache absent; runner will capture the audited fallback"
fi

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
