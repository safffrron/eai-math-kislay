# Week 01 — Track 1 — 40% target

Selected model: Round-14 `short_c_block64_activation`.

The physical checkpoint contains densely packed mixed-width integer codes,
FP16 group scales, uint8 row-block selectors, and BF16 protected tensors. It
restores to an ordinary BF16 Hugging Face checkpoint through `code.py`.

Required API:

- `convert_from_hf_checkpoint(model_name, output_path, sparsity=0.5)`
- `convert_to_hf_checkpoint(model_name, checkpoint_path, output_path)`

To recreate the compressed checkpoint, set:

```bash
export EAIMATH_BLOCK64_SOURCE=/path/to/checkpoints/r14_qwen3.5_short2500
export EAIMATH_BLOCK64_REPORT=/path/to/checkpoints/r14_short_c_block64_activation/block_adaptive_report.json
python convert_from_hf_checkpoint.py "$EAIMATH_BLOCK64_SOURCE" compressed.pt
```

To restore:

```bash
python dequantize_to_bf16.py Qwen/Qwen3.5-4B compressed.pt restored_hf
```

The final dedicated `CS6013` repository will vendor the required `eaimath`
packing/restoration package, evaluation scripts, experiment configuration,
quantitative results, and immutable artifact manifest. This research-tree folder
is the source scaffold, not yet the frozen grader URL.
