Muon serial reference
=====================

Build with `make`, then invoke `./main <rows> <cols> <repeat> <verify>`.
Rows are out_features and columns are in_features. Positive dimensions and
repeat counts are required. Any nonzero verify flag enables the CUDA source's
independent CPU reference and absolute parameter tolerance of 1e-2.
Unlike the CUDA executable, failed verification returns a nonzero status and
nonfinite results explicitly fail. Invalid/overflowing arguments are rejected.

The computation implements Nesterov momentum, Frobenius normalization, all
five quintic Newton-Schulz iterations, tall-matrix transposition, spectral
scaling, and parameter updates. Momentum and weights stay float32. Working
matrices use float containers whose values are rounded to bfloat16 after each
storage boundary. Matrix products accumulate in float32 in ascending k order.
Elementwise CUDA multiply-adds are expressed using std::fma. No GPU runtime,
OpenMP, threads, vendor BLAS or SIMD intrinsics are used.

Each matrix product packs the current right-hand matrix into one 32-column
float panel at a time and reuses that exact panel across output rows. Every
product and ascending-K addition is retained; partial panels use their actual
width. Panel allocation/copies occur inside the timed product. No products or
results are cached across optimizer steps or Newton-Schulz iterations. Gram
uses an exact transpose in the existing workspace before the product.
The change passed 946797 bitwise finite/edge/tail/repeated-step comparisons
under scalar, native and sanitizer builds, plus all outputs/intermediates of
six actual full-dimension single steps against the earlier loops. Bounded
single-step measurements are not full10000-step completion evidence.

Initialization preserves std::mt19937(19937), the float uniform distribution,
and the exact momentum/gradient/parameter draw order. Steady-clock timing
covers only the repeated optimizer computation, including normalization and
all matrix products; initialization, allocation and verification are excluded.

The CUDA norm's four-element grouping and block reduction tree are executed
serially. Final block additions follow increasing block index; GPU atomic
arrival order and cuBLAS tensor-core accumulation order can differ. This is
a deterministic fp32 reduction, not a claim of bit-identical CUDA output.
Spectral scaling remains float32 on the computation path, as in CUDA;
reference.h independently rounds the scaled update to bf16, exactly as the
source self-check does. That deliberate source discrepancy is retained.

reference.h is copied from ../muon-cuda/reference.h with only OpenMP pragmas
removed. Its separate double-precision norm, i,j,k products and explicit
transpose are retained. `make check` compares parameters and momentum across
ten shapes, with nonzero decay, and tests analytically known zero-update
decay and bfloat16 ties. This is not a comparison of two production step calls.

Standard versus bounded runs
----------------------------

benchmarks.yaml currently has no muon entry or regex/argument override.
`make run` preserves all four CUDA Makefile commands unchanged:

    ./main 3072 768 10 1
    ./main 768 3072 10 1
    ./main 3072 768 10000 0
    ./main 768 3072 10000 0

These dense cubic CPU workloads are expensive. `make smoke` is a separate
bounded check using 33x7 and 7x33, ten steps each, with verification enabled.
One-step runs at the full matrix dimensions are also bounded checks, not
completion of the standard repeat counts. See the worker checkpoint for
actual standard-run outcomes and deferred verification.

## Completed full-standard validation

All four original standard commands completed with exit 0, including both 10,000-repeat cases. Independent reference checks and bitwise refinement audits pass; GPU execution remains unavailable.
Earlier bounded timeouts and runtime estimates above are historical; they no longer indicate pending standard validation.
