#!/usr/bin/env bash
# Run from the Pandu research checkout. Private rehearsal only; no credentials/publishing.
set -euo pipefail
repo="$(pwd -P)"
private="$repo/.work/final-private"
kit="$private/kit"
previous="$repo/.work/midsem-official/compression20-0inq550h/evaluator"
revision=31e1a8dc7da23ca8d0ce7b6b8f008bb6a5dbaa64
test "$(git -C "$previous" rev-parse HEAD)" = "$revision"
test -x /home/kislay/miniconda3/envs/eai/bin/uv
export PATH="/home/kislay/miniconda3/envs/eai/bin:$PATH"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH UV_PROJECT_ENVIRONMENT VIRTUAL_ENV
export HF_HOME=/home/kislay/cache/huggingface
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${1:?physical GPU required}"
work="$(mktemp -d "$private/rehearsal.XXXXXXXX")"
echo "Private rehearsal in $work, GPU $CUDA_VISIBLE_DEVICES"
course="$work/course"
mkdir "$course"
# Clean export, never copy old results, previous Git credentials, or user env files.
git -C "$previous" archive "$revision" eval.sh measure_checkpoint_bits.py ensure_visual_zero.py evaluation configs datasets pyproject.toml | tar -x -C "$course"
python - "$course/pyproject.toml" "$previous/pyproject.toml" <<'PY'
import sys
from pathlib import Path
dst, src=map(Path,sys.argv[1:])
wheel="https://wheels.vllm.ai/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm-0.22.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl"
marker="[tool.uv.sources]\n"
intended=dst.read_text().replace(marker, marker+f'vllm = {{ url = "{wheel}" }}\n')
assert intended == src.read_text(), "Unexpected previous dependency modification"
dst.write_text(intended)
PY
cp "$previous/uv.lock" "$course/uv.lock"
python "$kit/scripts/stage_final.py" "$work/entries" --models "$repo"
cd "$course"
uv sync --locked --extra cuda129
export PATH="$course/.venv/bin:$PATH"
"$course/.venv/bin/python" "$kit/scripts/verify_private_final.py" "$work/entries" "$course" "$work/results"
