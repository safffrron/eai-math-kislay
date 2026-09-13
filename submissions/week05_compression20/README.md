# Week05 · 20% · protect-down mixed-bit quantization

Qwen3.5-4B, one fixed composite compression pipeline: brevity adaptation,
calibrated mixed-bit body weights, predictive embedding representation and
lossless stream compression. Fifty-one MLP gate/up matrices use calibrated
3-bit grids; all down projections retain the AutoRound 4-bit grids. GDN,
attention and embedding entries are unchanged from the fitted AutoRound source.
This is a trial contender, not our best private research model.

## Evaluate the submitted checkpoint

Use the course's unmodified `public-release/eval.sh`, Week 5, with these URLs:

- Code: https://github.com/safffrron/CS6013/tree/main/25M2111/Week05/Compression_20/Submission01
- Model: https://huggingface.co/safffrron/25M2111-Week05-Compression20-Submission01

The repository contains only `model.safetensors` (and HF `.gitattributes`).
It is a flat encoded representation, **not** a directly loadable dense model.
The official evaluator downloads it and invokes `decompress.py` below.
## Official evaluation verification — PASS

The exact released checkpoint passed the course's official `public-release/eval.sh`
on Pandu, recorded 14 September 2026: **status=ok, exit=0, verified=true**.
Measured size_frac: **0.197568 (19.7568%)**, within the 20% target.
The public sample contained **two questions: 2/2 correct and 2/2 parsed**.
This confirms end-to-end compatibility, not hidden-test accuracy.

Evaluator commit: `31e1a8dc7da23ca8d0ce7b6b8f008bb6a5dbaa64`.
The official shell script, prompt and grading logic were unchanged. The local
course environment explicitly selected the official **vLLM0.22.0+cu129** wheel
instead of the incompatible default PyPI CUDA13 binary. BF16, thinking enabled,
32,000 output tokens per question; one RTX6000 Ada GPU, memory utilization0.90,
max32 sequences. Successful workspace: `compression20-7gda8o08`.
HF revision: `ae12a46a9472bd7a582287135de02388f5ad6656`.

The decompressor has **no credential or interactive-input prompt** and uses
only the downloaded checkpoint. Repository authentication belongs to the
course evaluator and uses the evaluator operator's credentials, not the
student's token. Local verification is complete; a Google Form receipt is
separate and is not asserted by this README.

## Decompress manually — entirely offline

From this submission directory, with the dependencies already installed:

```bash
uv sync
uv run --no-sync python decompress.py \
  --model_name Qwen-3.5-4B \
  --checkpoint_path /absolute/path/to/downloaded-hf-checkpoint \
  --output_path /absolute/path/to/new-empty-bf16-output
```

Install dependencies while internet is available; then `uv run --no-sync`
does not resolve/install them. `model_name` is informational, never downloaded.
Only the local checkpoint directory is needed for decompression. Configuration,
tokenizer, predictive embedding state, codes, scales and aliases are inside the
file. The decoder reconstructs all text weights as BF16, ties the head correctly
and creates zero visual weights. No original model, calibration data or adapter
download is needed. No generation-time vocabulary mask is required or injected.

TA serving: vLLM0.22.0, BF16, temperature1, top-p0.95, top-k20, presence1.5,
repetition1, thinking on, 32,000 output tokens **per question**. Use the official
evaluator's prompt and verifier; this README does not override them.

## Size and local results

- Physical file: **1,709,568,267 bytes**; SHA256
  `c188ad0e9ab98647539ad2dfdea28dacf3830d3e2cfbfd4aab379ab8317d3fce`.
- TA-counted tensor bytes:1,709,510,011; text baseline8.0585GiB;
  size_frac **0.19756843888756653**, strictly below0.20.
- Conservative physical ceiling1,728,000,000 bytes; margin18,431,733.
- Local full-vocabulary BF16 screening in vLLM0.19.1: gate95/100,
  development36/100, main507/560. Main ties the matched Week2 control507/560;
  truncations fall21→4. Not a proven accuracy gain or a hidden-test result.

## Track 2: potential CUDA inference acceleration

The same released checkpoint can be nominated for Track 2 under the course's
clarification that a CUDA acceleration implementation is not required, but a
credible acceleration path must be explained.

Our underlying representation has calibrated mixed-bit weights: 51 MLP gate/up
matrices use three-bit grids, while down projections retain four-bit grids;
GDN, attention and embedding entries retain their fitted source precision. A
CUDA implementation could retain packed codes/scales on the GPU and dispatch
matrix-specific kernels. Each kernel would unpack and dequantize only the tile
being consumed, then feed BF16/FP16 tensor-core matrix multiplication, instead
of expanding the entire matrix in device memory. This can reduce resident weight
storage and weight-memory traffic, particularly during bandwidth-bound decoding.
Three-bit codes require explicit bit extraction, not assumed native three-bit
tensor-core arithmetic. Four-bit paths can use an appropriate packed-weight
implementation where its layout and quantization semantics match.

The outer lossless stream codec is decoded once at loading; it is not a claim
that zlib/LZMA accelerates matrix multiplication. Scales, protected tensors,
predictive embedding state, reconstructed full-vocabulary embeddings and kernel
workspace must all count toward actual device memory.

**Implementation and evidence boundary:** the submitted decompressor currently
exports a full BF16 model for the official evaluator. It does not implement the
proposed packed-weight CUDA kernels, and our eval.sh pass establishes neither a
CUDA speedup nor a 20% device-memory footprint. Mixed-bit dispatch, unpacking
overhead and batch size can offset bandwidth savings. Latency, throughput and
peak VRAM would need separate measurement against the same BF16 baseline.

## Reproduce compression

Compression training is separate from offline decompression and requires local
training data and GPU dependencies. The frozen implementation is included under
`compression/training` and `compression/vendor`. The selected model was built
using torch2.10, transformers5.14.1, GPTQModel7.3.2 (audited protobuf6.33.6
metadata override), AutoRound0.14.2 and PEFT0.18.0. Do not install that historical
training stack into the TA's vLLM environment. The default `uv sync` installs
only decoder dependencies; it does not install quantization training packages.

Supply `traces.jsonl` and `r35/gold.jsonl` in a local calibration directory.
These are train-only corpora; `gold.jsonl` must contain at least128 train
completions reaching2048 tokens. No eval sample or hidden benchmark is used.
Exact research reproduction requires the original frozen corpora, not arbitrary
replacement data. They are not decoder dependencies or embedded in HF.

```bash
# In the training-capable environment; expose one free GPU.
CUDA_VISIBLE_DEVICES=0 python compress.py \
  --model_name Qwen-3.5-4B \
  --checkpoint_path /absolute/path/to/original-bf16-model \
  --calibration_dir /absolute/path/to/train-only-calibration \
  --work_dir /absolute/path/to/new-empty-training-work \
  --output_path /absolute/path/to/new-compressed-output
```

Use `--prepared_source` only if the input is already the short2500 teacher.
Full reproduction runs SFT, both calibrated GPTQ sources, AutoRound200, the
frozen protect-down substitutions and final lossless encoding. Fresh training
can vary numerically across runtimes. Final size is measured, not assumed.
The portable full-training wrapper has not been rerun end-to-end on the 4B
model; the selected retained stages were run on Pandu.

To reproduce only the **final packaging** from the retained fitted states:

```bash
python compress.py --model_name Qwen-3.5-4B \
  --checkpoint_path /absolute/path/to/short2500-teacher \
  --autoround_artifact /absolute/path/to/ar_200.ptz \
  --gptq_artifact /absolute/path/to/r13_m3l4a8e8.ptz \
  --output_path /absolute/path/to/new-compressed-output
```

Packaging-only mode is not a claim to retrain from scratch. It freezes the same
51-matrix selection in `compression/selection.json`; it never adapts to evaluation
questions. Reports are written **outside** the HF payload directory. Do not
change this weekly code or HF checkpoint after form submission.
