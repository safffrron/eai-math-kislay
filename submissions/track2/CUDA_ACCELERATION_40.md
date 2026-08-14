# CUDA acceleration path — 40% model

The submitted checkpoint is identical to the Track 1 40% block64 artifact. The
current course path expands it to BF16, but the packed block representation is
designed so its dominant matrix multiplications can execute directly on CUDA.

## Accelerable representation

Each large output matrix is divided into contiguous blocks of 64 output rows.
Every block has one selector choosing its packed weight width. MLP blocks use
4/5/6/8 bits, Gated DeltaNet blocks use 5/6/8 bits, and full-attention blocks
use 8/12/16 bits. Activations remain BF16.

At model load time, row blocks can be grouped by selected width. A WnA16 CUDA
kernel then dequantizes packed 4/5/6/8-bit tiles in registers or shared memory,
performs the fused matrix multiplication, and scatters or concatenates the
64-row outputs into their original order. The row-block size is naturally
compatible with tiled GPU output dimensions. Humming provides packed INT1–INT8
weight/BF16-activation kernels on SM80+ hardware; INT4 and INT8 also have
established tensor-core-backed weight-only paths.

The relatively few 12-bit or BF16 blocks can use a fallback BF16 GEMM. Therefore
the acceleration claim does not depend on a specialized 12-bit kernel: the
largest compressed portions use supported low-bit widths while precision is
retained for sensitive blocks. The one-byte selectors are static metadata and
can be compiled into the dispatch plan once at load time.

The course does not require implementing this runtime. A production validation
would compare direct packed kernels with the restored BF16 model at real Qwen
shapes and separately measure the small recurrent projections.

Relevant implementations:

- Humming packed INT1–INT8 WnA16 kernels: https://github.com/inclusionAI/humming
- Marlin weight-only CUDA kernels: https://github.com/IST-DASLab/marlin
