# CUDA realization — Week 02 20%

The submitted evaluation path restores BF16 for compatibility; it does not
claim a measured custom-kernel speedup. The physical representation can avoid
that materialization in a CUDA runtime:

- dispatch the W3 MLP, W4 Gated DeltaNet, and W8 attention matrices to packed
  WnA16 GEMMs (for example the Humming family of 2–7-bit kernels);
- evaluate the unmerged rank-8 residual as two small CUDA GEMMs and add it to
  the corresponding packed-base output, the standard low-rank inference path;
- project only the retained 30,000 vocabulary rows and scatter those logits to
  original token IDs instead of multiplying by a zero-filled 248k-row head.

The recurrent state, normalization, bias, and small control tensors remain
BF16/FP32. A production implementation must benchmark Qwen3.5's small GDN
projection shapes independently and validate logits against this BF16 restore.
