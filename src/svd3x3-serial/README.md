# Serial fixed-sweep 3×3 SVD benchmark

`make run` retains the original 1,048,576-matrix Dataset_1M input and all 1,000
repetitions. The original FP32 quaternion/Jacobi/QR algorithm, four Jacobi sweeps,
signed diagonal S and 21-field U/S/V layout are unchanged. The input is read as
one stream and interpreted with the source's structure-of-arrays indexing.
There is no transposition, generic SVD replacement, extra sweep, precision
promotion, SIMD, threading, offload or cached result.

The dataset is the payload of the existing CUDA `dataset.tar.bz.dvc` archive,
MD5 `e8debcfcf51c47eab7f9a522012b6db2`, 28,484,187 bytes. Place Dataset_1M.txt
under `data/`; payload SHA256 is
`3609bbd42b4a05d92b08630965ec94ecd0e27522b110aa93c4dcb7292e7a21cb`.
Only the missing exact original standard path falls back to this owned copy.
Other missing files fail. Input/repeat/allocation/finite-data checks are defined.
The native source comparison now checks all 21 fields per matrix, retaining
the original absolute `1e-3` threshold and source failure/status convention.

Accuracy limitation: all 22,020,096 outputs match separately compiled original
OMP source bit-for-bit, but the original fixed-sweep approximation exceeds a
supplemental `1e-3` per-entry reconstruction criterion on 4,641 matrices. Maximum
scaled reconstruction error is 0.0370571; maximum relative Frobenius residual is
0.00921627. Orthogonality, squared-norm and absolute-S ordering checks pass.
This is source-compatible benchmark coverage, not a claim of `1e-3` mathematical
reconstruction accuracy on every matrix. No tolerance was widened to hide it.

`SVD3X3_SERIAL_DUMP=/absolute/prefix` writes actual input/output FP32 buffers
after timing. Contraction is disabled to preserve source explicit FP32 rounding.
The original union bit manipulations rely on the supported GCC/Clang convention
for 32-bit IEEE floats. No executed GPU arithmetic-parity claim is made.
