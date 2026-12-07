# Track 1, 20%

Use a local multimodal Qwen3.5-4B BF16 base for compression. The released
checkpoint stores packed 3-/4-bit projection codes, packed embedding rows,
protected higher-precision tensors and deletion indices. Decompression emits
a local BF16 Qwen3.5-4B checkpoint with tokenizer and chat template.

```bash
uv sync
uv run python decompress.py --model_name Qwen-3.5-4B --checkpoint_path /path/to/downloaded-checkpoint --output_path /path/to/empty-restored
```

To train and compress again (CUDA GPU; allow substantial scratch space on the
output filesystem), use the local original, not the compressed download:

```bash
uv run python compress.py --model_name Qwen-3.5-4B --checkpoint_path /path/to/local-bf16-base --output_path /path/to/empty-compressed
```

Training inputs are bundled. Neither entry point resolves `--model_name` on
the Hub. Independent GPU retraining is not guaranteed to be bit-identical.
