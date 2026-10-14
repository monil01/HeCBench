# LUD CPU serial reference

`make run` preserves the original **single** `./main -s 8192` factorization.
No warmup/repeats, smaller matrix, cached result, pivoting or double-precision
production substitute. `make check` runs independent phase/known-factor checks.
Make and CMake use host g++/C++ only with contraction/vectorization disabled.

kernels.cpp visits all logical16-lane diagonal,32-lane perimeter and256-lane
internal teams, separating every original shared-memory load/compute barrier.
The diagonal lower-column and upper-row phases retain each sequential FP32
subtract/divide; perimeter triangular solves retain their order; internal tiles
accumulate16 FP32 products then perform one subtraction. All matrix entries
and the final diagonal block are processed. Negative pivots remain permitted;
there is no pivot perturbation/reordering. Zero/nonfinite used pivots fail.

common.cpp/common.h are local copies of ../lud-cuda/common. The generator
is the original symmetric Toeplitz construction, retaining the exact
`float lambda=-.001; coefficient=10*exp(lambda*i)` expression and mirrored
coefficient indices. Here exp(float) and the multiply both resolve to FP32,
not a new double-precision generator. An independently compiled untouched
original generator verifies all67,108,864 input values bit-for-bit.
Coefficient storage is heap-based rather than a variable-length stack array;
unsafe files, allocation failures and nonfinite input are rejected explicitly.
Original generator attribution is retained.

The original standard does not verify unless `-v` is supplied. Optional
LUD_INPUT_DUMP/LUD_OUTPUT_DUMP environment paths export complete binary32
matrices **outside** the timed LU for independent checking, without altering
the original argv. `fullcheck 8192 input.f32 output.f32` independently performs
global-index reference LU (not production/shared-lane code), compares every
output bit, and reconstructs all entries twice: original common.cpp FP32
accumulation order and independent real-valued product. Both retain the
original absolute **0.0001** threshold. Failures/nonfinite results return
nonzero; diagnostics are bounded but full mismatch counts are retained.
No tolerance widening or forced PASS if physical FP32 quality fails.

accuracy.cpp checks every phase against a distinct global-index triangular
algorithm, known dyadic L/U with exact factors, reconstruction, tile boundaries
and pivot/nonfinite failures. Production never uses this oracle. The inherited
unused matrix_multiply helper is not a correct product (it overwrites), is
unchanged for provenance, and is never used as verification ground truth.

CLI remains -s/--size, -i/--input, -v/--verify; dimensions must be positive
multiples of16, including file inputs. No padding/reduced standard. GPU
unavailable: original OMP/CUDA source audit and host/math verification only,
not a measured GPU match. No authored SIMD/concurrency/offload/new templates.
