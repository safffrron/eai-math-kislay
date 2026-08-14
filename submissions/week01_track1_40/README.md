# Week 01 — Track 1 — 40% target

Selected model: Round-14 `short_c_block64_activation`.

Enrollment: `25M2111`

Required repositories:

- GitHub: `https://github.com/safffrron/CS6013/tree/main/25M2111/Week01/Track1_40/Submission01`
- Hugging Face: `https://huggingface.co/safffrron/25M2111-Week01-Track1-40-Submission01`

The physical checkpoint contains densely packed mixed-width integer codes,
FP16 group scales, uint8 row-block selectors, and BF16 protected tensors. It
restores to an ordinary BF16 Hugging Face checkpoint through `code.py`.

Measured artifact: 3,350,387,629 on-disk bytes and 3,349,966,080 tensor
payload bytes. SHA256:
`662c5d2d170b18e23297b27fc0099831f1dcce1c836109d0e5d45dd85ff37d09`.

The physically restored checkpoint scored .980 on the n=100 gate, .914 on the
n=560 checkpoint suite, and .540 on the sealed n=63 holdout. Exact metrics are
in `results/week01-results.json`. Those recorded evaluations used a 32,768-token
generation cap. The submitted public evaluation pipeline defaults to 65,536
new tokens to reduce truncation on long reasoning traces; callers can override
the cap explicitly.

## Method in plain language

A transformer matrix is not equally sensitive everywhere. Instead of assigning
one precision to an entire tensor, this method divides each large output matrix
into blocks of 64 rows. Calibration traces estimate how much model behavior
changes if each block is stored at each allowed precision. An exact byte-budget
allocator then spends extra bits on the blocks where they prevent the most
activation error, while insensitive blocks stay cheaper.

The artifact stores one byte identifying the chosen width for each block, dense
integer codes, and FP16 scales. Decompression reconstructs ordinary BF16 tensors
before inference. Block size 64 won empirically: whole-tensor allocation was too
coarse, while blocks of 16 or 4 added selectors and fitted noise from only 32
sensitivity traces. Their n=560 accuracies were .923, .925, and .921 versus
.929 for block64 in the expanded selection evaluation.

Uniform INT8 was not eligible for the 40% target. With group-128 FP16 scale overhead,
the 4.206B-parameter text model would occupy about 4.27 GB, or 50.8% of the
8.412 GB BF16 denominator. Component experiments nevertheless showed GDN at
8-bit was effectively lossless, so the allocator retains high precision where
useful while compressing the dominant MLP and embedding more aggressively.

Required API:

- `convert_from_hf_checkpoint(model_name, output_path, sparsity=0.5)`
- `convert_to_hf_checkpoint(model_name, checkpoint_path, output_path)`

`sparsity=0.5` is inherited from the supplied starter evaluator and controls
only its toy column-pruning example. The block64 implementation accepts the
argument for API compatibility and intentionally ignores it. This artifact is
not a 50%-sparse model; compression comes from mixed-width packed weights.

To recreate the compressed checkpoint, set:

```bash
export EAIMATH_BLOCK64_SOURCE=/path/to/checkpoints/r14_qwen3.5_short2500
export EAIMATH_BLOCK64_REPORT=/path/to/checkpoints/r14_short_c_block64_activation/block_adaptive_report.json
python convert_from_hf_checkpoint.py "$EAIMATH_BLOCK64_SOURCE" compressed.pt
```

The exact `block_adaptive_report.json` is stored beside the compressed artifact
in the Hugging Face repository and is downloaded automatically when a local
report is not supplied. To recreate the selected learned weights rather than a
base-model quantization control, first run `training/reproduce_source.sh` and
pass that merged source through `EAIMATH_BLOCK64_SOURCE` as above.

To restore:

```bash
python dequantize_to_bf16.py Qwen/Qwen3.5-4B compressed.pt restored_hf
```

The dedicated `CS6013` repository vendors the required `eaimath`
packing/restoration package, evaluation scripts, experiment configuration,
quantitative results, and immutable artifact manifest. The multi-gigabyte
checkpoint itself is stored in the prescribed public Hugging Face repository,
not Git. The Hugging Face repository also contains root-level `code.py`,
`pyproject.toml`, sibling `src/eaimath`, and `block_adaptive_report.json`, so the
conversion entry point can be imported from a downloaded Hub snapshot.
