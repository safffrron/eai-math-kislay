# Week 05 / Compression 10 / Submission 01

Enrollment: **25M2111**. Base: **Qwen/Qwen3.5-4B**, BF16.
Stored representation: densely packed 3-level/8-level codes, BF16 learned
centroids, INT8 retained embeddings and predictor, BF16 protected parameters,
then lossless coding into flat UINT8 safetensors streams. Output: a standard
BF16 Hugging Face model with zero visual parameters and the full tokenizer.

## Evaluate the downloaded checkpoint (offline)

Run from this `Submission01` directory. Python3.11/3.12 is supported.
The `eai` environment and original model are **not** required.

```bash
uv sync
uv run python decompress.py \
  --model_name Qwen/Qwen3.5-4B \
  --checkpoint_path /absolute/path/to/downloaded-hf-checkpoint \
  --output_path /absolute/path/to/new-empty-bf16-directory
```

Without uv, install this folder's declared dependencies in your Python
environment and run the same `python decompress.py` command. Install/cache
dependencies before entering an offline compute node.

The checkpoint directory needs **only `model.safetensors`**. All configuration,
tokenizer assets and learned reconstruction information are inside it. No HF
network call or reference-model cache is used. `model_name` is informational;
`checkpoint_path` is the only model input. Use an empty output directory.
Restoration is CPU-only; allow approximately24GB free RAM and10GB output disk.
Serve the resulting HF directory with the course vLLM evaluator in BF16.
No private output-token mask is required or applied by this decompressor.

Expected compressed SHA256:
`d47a75531e1bfac0482606e705a3e7366c1e3494fa76b25c0cfcd391843f4338`.
Expected file size: **847,371,973 bytes**, below the conservative864,000,000-byte
10% ceiling. Check with `sha256sum /path/to/model.safetensors`.

## Official evaluation verification — PASS

The exact released checkpoint passed the course's official `public-release/eval.sh`
on Pandu, recorded 14 September 2026: **status=ok, exit=0, verified=true**.
Measured size_frac: **0.097924 (9.7924%)**, within the 10% target.
The public sample contained **two questions: 2/2 correct and 2/2 parsed**.
This confirms end-to-end compatibility, not hidden-test accuracy.

Evaluator commit: `31e1a8dc7da23ca8d0ce7b6b8f008bb6a5dbaa64`.
The official shell script, prompt and grading logic were unchanged. The local
course environment explicitly selected the official **vLLM0.22.0+cu129** wheel
instead of the incompatible default PyPI CUDA13 binary. BF16, thinking enabled,
32,000 output tokens per question; one RTX6000 Ada GPU, memory utilization0.90,
max32 sequences. Successful workspace: `compression10-lmg8pi8r`.
HF revision: `7823479e22ab70acc23641e42945ac1a68442c4d`.

The decompressor has **no credential or interactive-input prompt** and uses
only the downloaded checkpoint. Repository authentication belongs to the
course evaluator and uses the evaluator operator's credentials, not the
student's token. Local verification is complete; a Google Form receipt is
separate and is not asserted by this README.

## Track 2: potential CUDA inference acceleration

The same released checkpoint can be nominated for Track 2 under the course's
clarification that a CUDA acceleration implementation is not required, but a
credible acceleration path must be explained.

Our underlying representation uses packed three-level/eight-level weight codes
and learned BF16 centroids, with protected higher-precision parameters. A CUDA
implementation could keep codes and small codebooks resident on the GPU, unpack
codes and gather centroids per matrix tile, then feed reconstructed tiles directly
to BF16/FP16 tensor-core matrix multiplication. Fusing this lookup with matrix
multiplication avoids materializing a complete dense weight matrix in GPU memory
and can reduce weight-memory traffic, especially during bandwidth-bound decoding.
This is not a claim that the GPU has native ternary or three-bit tensor cores.
Protected tensors, centroid tables, embedding state and kernel workspace must
all be included in runtime memory accounting.

The outer lossless stream codec is an on-disk packaging step. It would be decoded
once at loading to obtain the packed representation; it is not itself an
inference acceleration technique. Reconstructed full-vocabulary embeddings and
any cached dense tensors also count toward actual device memory.

**Implementation and evidence boundary:** the submitted decompressor currently
exports a full BF16 model for the official evaluator. It does not implement the
proposed packed-weight CUDA kernels, and our eval.sh pass establishes neither a
CUDA speedup nor a 10% device-memory footprint. Kernel lookup/unpacking overhead,
batch size, and the share of protected weights determine whether the proposed
implementation is faster; latency, throughput and peak VRAM would need separate
measurement against the same BF16 baseline.

## Reproduce compression from a local base

Compression is a training job; decompression above never runs training.
Install training dependencies with `uv sync --extra train`. Supply the frozen
local calibration inputs in `compression/calibration/`, or pass
`--calibration_dir /path/to/calibration`. Required layout:

```text
calibration/
  traces.jsonl
  shared.pt
  r38/a_train512.jsonl
  r38/a_val64.jsonl
  r38/manifest.json
  r39/a_train.jsonl
  r39/a_val.jsonl
  r39/manifest.json
```

`shared.pt` holds the selected token IDs and token-string predictor, not base
model weights. These learned fields are charged inside the released checkpoint.
Calibration corpora are **not bundled in this code-only package**; retain the
recorded corpora/manifests for reproduction. They are not inference inputs.
The research helper `191_prepare_week5_calibration.py` assembles them on the
author's server without copying evaluation sets or any reserved model.

```bash
uv run --extra train python compress.py \
  --model_name Qwen/Qwen3.5-4B \
  --checkpoint_path /absolute/path/to/local-bf16-base \
  --output_path /absolute/path/to/new-compressed-directory
```

Optional: `--work_dir /path/to/training-work`, `--device cuda:0`.
If the input is already the recorded short2500 BF16 teacher, add
`--prepared_source` to skip source SFT. Training preserves the original
three-sweep local reconstruction, global KD and long-context KD recipes.
Retraining can take many hours on a48GB CUDA GPU. GPU/library nondeterminism
means newly trained files need not match the released SHA or accuracy.
The full-scale **portable retraining wrapper has not been rerun**; the underlying
training implementations produced the recorded model in the research workspace.

To reproduce only the exact packing from an already learned R39 representation,
explicitly add `--pack_learned /path/to/a_long_kd.pt --prepared_source`, supplying
the recorded short2500 teacher's local HF directory as `checkpoint_path`.
This is packaging, **not retraining**. The source supplies runtime assets;
the learned `.pt` supplies all compressed text parameters. No output is
eligible unless its complete physical size passes the enforced ceiling.

## Repository/checkpoint locations

- Code: https://github.com/safffrron/CS6013/tree/main/25M2111/Week05/Compression_10/Submission01
- Checkpoint: https://huggingface.co/safffrron/25M2111-Week05-Compression10-Submission01

Do not change the weekly code or HF checkpoint after submitting the form.
The HF repository must contain no README, code, notebook, training log or report.
