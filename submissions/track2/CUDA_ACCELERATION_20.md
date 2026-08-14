# CUDA acceleration path — 20% model

The submitted checkpoint is identical to the Track 1 20% artifact. The course
evaluation path restores it to BF16, but its underlying representation can be
executed directly on CUDA without changing the learned quantized values.

## Accelerable representation

- MLP weights are packed 3-bit GPTQ codes with group-128 FP16 scales.
- Gated DeltaNet linear weights are packed 4-bit GPTQ codes with group scales.
- Full-attention projections use 8-bit weight-only quantization.
- Activations remain BF16 (`W3A16`, `W4A16`, and `W8A16`).
- Only 30,000 output rows are retained explicitly.

A CUDA weight-only GEMM can load packed codes, dequantize a tile into registers
or shared memory, and fuse that tile with the BF16 matrix multiplication. No
full BF16 weight matrix needs to be materialized. Three-bit execution is not
merely hypothetical: Humming exposes packed INT1–INT8 weight/BF16-activation
kernels on SM80+ GPUs, while standard CUDA tensor-core paths cover INT4/INT8.
The artifact's portable code stream can be repacked once into the kernel's
preferred layout without changing codes or scales.

The compact vocabulary also admits direct acceleration: embedding lookup can
gather a retained row or reconstruct only the requested omitted row, while the
output head can multiply against the 30,000 retained rows and scatter their
logits back to original token ids. This avoids a dense 248,320-row output GEMM.

Zlib is only a lossless storage transport and is decompressed once at load time;
it is not part of the CUDA speedup claim. Protected recurrent state parameters
remain BF16. A production kernel implementation should benchmark the smaller
Gated DeltaNet projections separately rather than extrapolating only from MLP
shapes.

Relevant implementations:

- Humming packed INT1–INT8 WnA16 kernels: https://github.com/inclusionAI/humming
- Marlin weight-only CUDA kernels: https://github.com/IST-DASLab/marlin
