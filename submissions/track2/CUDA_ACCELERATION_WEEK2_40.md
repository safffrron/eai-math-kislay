# CUDA realization — Week 02 40%

The submitted evaluation path restores BF16 for compatibility; no unmeasured
speedup is reported. The physical artifact stores dense fixed-width integer
codes and a one-byte precision selector per 64-row block. A CUDA runtime can
bucket blocks by selector, dispatch W4/W5/W6/W8 WnA16 kernels, and concatenate
their outputs without materializing the full BF16 matrix. Humming-style packed
2–7-bit kernels cover the non-native 5- and 6-bit widths; W4/W8 may also use
native CUDA weight-only kernels.

Protected recurrent controls and small tensors remain BF16/FP32. The required
engineering validation is direct-kernel versus restored-BF16 agreement on the
actual MLP, attention, and small GDN projection shapes.
