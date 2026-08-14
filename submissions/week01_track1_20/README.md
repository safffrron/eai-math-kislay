# Week 01 — Track 1 — 20% target

Selected model: Round-13 `short_b_m3l4a8e8_body_token_zlib`.

Enrollment: `25M2111`

- GitHub: `https://github.com/safffrron/CS6013/tree/main/25M2111/Week01/Track1_20/Submission01`
- Hugging Face: `https://huggingface.co/safffrron/25M2111-Week01-Track1-20-Submission01`

The physical artifact is 1,626,481,790 bytes (19.34% of the conservative
8.412 GB BF16 denominator), leaving 55,918,210 bytes below the 20% ceiling.
It scored **0.879** accuracy on the n=560 checkpoint suite after physical
restoration, with 0.970 parse rate and 0.037 truncation rate.

## Method

The source model first receives a small completion-only LoRA adaptation that
encourages shorter correct reasoning. Large MLP matrices are then calibrated
with 3-bit GPTQ, Gated DeltaNet linear projections with 4-bit GPTQ, and full
attention with 8-bit weights. Recurrent controls, norms, biases, and other small
sensitive tensors remain BF16.

The tied embedding/output table stores 30,000 train-ranked original token rows
at 8 bits. A 701,760-byte deterministic token-string predictor reconstructs
omitted input rows. The physical evaluation restricts output logits to the
stored original token ids. Finally, zlib losslessly reduces the serialized
artifact from 1,790,943,184 to 1,626,481,790 bytes; decompression does not alter
any quantized code or scale.

Recorded evidence used a 32,768-token cap. The submitted evaluation script
defaults to 65,536 new tokens and repetition penalty 1.20.

## Required API

- `convert_from_hf_checkpoint(model_name, output_path, sparsity=0.5)`
- `convert_to_hf_checkpoint(model_name, checkpoint_path, output_path)`

`sparsity=0.5` is part of the supplied starter evaluator's function signature.
It controls the starter's toy column-pruning example, but is deliberately
ignored by this GPTQ recipe. This model is not 50% sparse; its size comes from
mixed-bit quantization, compact vocabulary rows, and lossless serialization.

## Reproduction

```bash
python -m pip install -e '.[compress,eval]'
./training/reproduce_source.sh data/traces.jsonl 0 work/short2500
./compression/reproduce_gptq.sh work/short2500 data/traces.jsonl 0 work/b20
export EAIMATH_B20_GPTQ_SOURCE="$PWD/work/b20/gptq_m3l4a8e8"
export EAIMATH_VOCAB_CORPUS="$PWD/data/traces.jsonl"
export EAIMATH_PREDICTOR_DEVICE=cuda:0
python convert_from_hf_checkpoint.py Qwen/Qwen3.5-4B compressed.ptz
python dequantize_to_bf16.py Qwen/Qwen3.5-4B compressed.ptz restored_hf
./evaluation/run_public_eval.sh restored_hf 0 compressed.ptz.keep_ids.json
```

The public Hugging Face repository stores the compressed `.ptz` artifact, its
JSON sidecar, the exact `keep_ids` JSON, root-level `code.py`, `pyproject.toml`,
and the sibling `src/eaimath` runtime imported by `code.py`.
