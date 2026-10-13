MXFP6 GEMM serial reference
=========================

Build with `make`; `./main <repeat>` retains the original single-argument CLI.
`make run` invokes `./main 100` with M=N=8192 and K=512,1024,2048,4096,8192.
All dimensions, repeat counts and the five-case sweep are unchanged. There is
one untimed warmup matmul per case. No external data or random seeds are used.

The computation reads row-major FP6 E2M3 A(M,K) and B(N,K), packed four six-bit
codes per three bytes. One unsigned E8M0 scale applies per 32 K elements.
Inputs retain source fill code 0x08 (1) and scale code 127 (1). It computes
D = alpha*(A*a_scale)@(B*b_scale)^T + beta*C with FP32 accumulation and BF16
round-to-nearest-even output. Standard alpha=1, beta=0; the tested helper
supports nonzero beta with C aliased to D, as in the cuBLAS descriptor.
Output D is column-major with leading dimension M.

Every output derives from an actual dot product, not the known analytical K.
Encoded rows and their block scales are compared on every call. Exact duplicate
rows reuse the ascending-K float dot computed from actual unpacked/scaled
values, then write every output with its individual beta*C epilogue. Nonuniform
inputs retain the general full-dot path. No cross-repeat result cache. Packing/setup
and scratch allocation are outside timing. Each timed matmul includes FP6
unpacking, scale decoding/application, accumulation and BF16 conversion.
The general implementation decodes B transposed for contiguous column-tile
accumulation. Reduction follows ascending K in FP32; GPU tensor-core order
can differ. No concurrency, GPU runtime, vendor BLAS or explicit SIMD is used.

Real steady-clock timing includes equality scans, decoding/scaling, dot work
and every output write; it excludes warmup and verification. Reported dense
TFLOPS is nominal dense-equivalent work, not actual scalar instruction rate.
GPU-specific timing
labels become `Average serial Matmul execution time ... (us)` and
`Average serial Matmul performance ... (TFLOPS)`. Matrix labels and source
`Verification: expected ..., max abs error ... -> PASS/FAIL` are preserved.
Verification uses the independent uniform-input analytical expectation and
the source threshold max_error <= .01*(abs(expected)+1). Nonfinite outputs
explicitly fail, and failure exits nonzero. Invalid repeat counts are rejected.
The CPU implements the operation regardless of GPU capability; CUDA-only
hardware/toolkit/heuristic skips do not apply to the host implementation.

Format discrepancy in the source helper
--------------------------------------

The source helper's unused E2M3 subnormal decoder multiplies the mantissa by
an extra .5, and its UE8M0 code 255 decoder returns infinity. The host decoder
implements the actual formats: E2M3's minimum subnormal is .125, and UE8M0's
code 255 is NaN. See OCP MX v1.0 sections 5.3.2/Table 4 and 5.4.1/Table 7:
[OCP specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf).
These corrections never alter source standard initialization or its analytical
verification: only normal code 0x08 and scale 127 are used there.

Host scales use logical row/block order from the source mathematical contract.
The standard scale tensor is uniformly 127, so cuBLAS's tiled physical scale
layout has no numerical effect. Nonuniform test arrays are host logical inputs,
not a claim of native GPU tiled scale-buffer compatibility.

Separate bounded checks
----------------------

`make smoke` builds a separate `smoke-main` executable: M=16,N=24,repeat=3,
K=128,256,512,1024,2048. It calls the same full matmul; the standard main CLI
and workload are unchanged. `make check` exhaustively checks all 64 FP6 codes,
all 256 UE8M0 scale encodings, packed bytes and BF16 ties/NaN/signed-zero, then
compares rectangular nonuniform GEMMs with an independent table/double GEMM
and numeric nearest-even BF16 oracle. It tests varying row/block scales,
positive/negative/subnormal FP6 values, column-tail tiles and repeated beta*C.
Analytical uniform-input checks also exercise every standard K at M=2,N=3.

`make shape-check` performs just the first full matrix shape (8192,8192,512)
with a warmup and repeat=1. This is separately bounded accuracy/timing evidence,
not completion of the repeat=100 five-case standard sweep.

There is no blas-mxfp6gemm entry in benchmarks.yaml; CUDA Makefile args are the
standard contract. The coordinator completed the original five-case100-repeat
sweep with zero error for every full output. GPU comparison remains unavailable;
independent signed/nonunit/beta and fresh-mutation fallback tests also pass.
