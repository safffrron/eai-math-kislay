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

The selected file passed full-model offline reconstruction on the author's
server. **Final vLLM0.22 serving validation is pending**; this package is being
staged, not a claim of a completed form submission.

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
