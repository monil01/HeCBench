Plain C++17 FP32 sampled dense-dense matrix multiplication. `make run` preserves
both original commands:

- `./main 32 1024 1024 1024 1024 1000 1`
- `./main 32 4096 4096 4096 4096 1000 0`

There are no warmups. A and B are fully dense, using original init_matrix with
A_size/B_size. C alone uses nnz to generate its CSR mask. All source srand(123)
shuffle resets and implicit drand48 initialization/consumption are retained.
CSR values and row/column indices are initialized using the original utility.

Production computes alpha=1, beta=0, using only FP32 products and sums. Every
repeat executes every batch/nonzero/K product. A fixed sixteen-partial FP32
reduction and balanced merge provide deterministic order. The cuSPARSE vendor
instruction order is unavailable; this is a documented mathematical serial
interpretation, without a GPU numerical-match claim or precision promotion.

Optional preprocessing copies B into exact column-contiguous CPU layout before
timing: bt[batch*K*N+col*K+k]=B[batch*K*N+k*N+col]. It computes no products.
The kernel is a separate translation unit without LTO, preserving actual calls
inside the timed repeat loop. No across-repeat cache, zero-product shortcut,
thread/offload API or authored SIMD is used. Timing is steady-clock computation
only and retains the source Average execution time of SDDMM label.

With verify enabled, the unchanged source utility computes every dense expected
C cell using FP32 products and double accumulation, then gathers CSR. Double
arithmetic is expected-only. The original absolute 1e-2 check and PASSED/FAILED
strings are retained, with nonfinite failures and nonzero failed exit. With
verify=0, only the timing line is printed; no native success verdict is invented.
Independent private math/RNG/CSR/layout tests validate the second standard.
