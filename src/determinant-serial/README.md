# Determinant serial accuracy reference

The CUDA benchmark uses FP32 lower-triangle Cholesky on its fixed symmetric
11x11 input, multiplies the 11 factor diagonal entries, then squares the
product. The original recipe is `./main 1000`. All 1000 calls copy the original
input and recompute the factor and diagonal product. The strict source test
`abs(result - 2048) < 0.05` is unchanged. The old serial FP64 pivoted Gaussian
elimination and reduced repeat count were not equivalent and are replaced.

This is a plain CPU implementation of opaque vendor API mathematics, not a
reconstruction of cuSOLVER/Thrust internal instructions. Column-major lower
Cholesky uses FP32 left-looking scalar dot accumulation; diagonal multiplication
uses ascending FP32 order. No original public API specifies the vendor's
internal FP32/reduction order, so no GPU bitwise or performance parity is claimed.
Only the lower triangle is used and the upper triangle is left untouched, as
specified by [NVIDIA potrf documentation](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdn-t-potrf).
The archived 10.2 API documentation specifies the same contract.

`make`, `make run`, `make check` work with a host GNU C++ compiler. Standalone
or parent CMake provides `determinant-serial` and `determinant-accuracy`.
Production uses no FP64 arithmetic, templates, SIMD intrinsics, threads, external
libraries, result caches or collapsed repetitions. Kernel translation units are
compiled without LTO, fast math or contraction. Opaque separate calls prevent
cross-call constant folding. Invalid CLI/nonfinite/factorization or capture
errors return nonzero instead of printing a false PASS.

Set `DETERMINANT_CAPTURE=/absolute/new/file` to retain actual original input
and every physical call's 121 factor-buffer words, 11 extracted diagonal words,
product, square, info and call index. Capture is exclusive-create, lossless,
native-endian and IEEE binary32. No expected-data regeneration or sampling.
Its optional budget is 20MB; an oversized capture request fails before work,
never silently shortens the ordinary workload. `./accuracy capture-file` checks
all states. Capture observation is outside split per-call CPU timings; the input
copy, factorization and diagonal multiplication remain inside. Per-call clocks
and recording can affect CPU performance; GPU timing parity is not claimed.
Observer squares of earlier products are outside timing; the source only uses
the final square. Native final output retains its original lines.

Accuracy independently checks every output by fraction-free exact integer
Bareiss elimination, exact positive leading principal minors, long-double
Cholesky, full LLT reconstruction and a separately organized FP32 right-looking
API reference. The exact original determinant is 2048; canonical actual FP32
result is 2048.00244140625, an error of 0.00244140625, below unchanged 0.05.
The same 0.05 budget is used for additional factor-reference diagnostics;
these are not original factor checks. Reconstruction has a separate operation-
count diagnostic bound `32*n*FLT_EPSILON*(abs(Aij)+sum(abs(Lik*Ljk))+1)`;
it never changes the native determinant criterion. Integer and long-double
arithmetic exist only in the verifier, not production. GNU signed128 integer
support is required for exact bounded default/fixture Bareiss calculations;
this is not an arbitrary-size determinant library.

Fixtures include all sizes1..11, asymmetric lower/upper storage, positive,
singular and indefinite matrices and known exact integer determinants.
Sanitizers and CMake are checked separately. Runtime metadata and original
source checksums are private under `.porting-state/porting_logs/determinant-serial`.
No measured GPU comparison is available. Modified 2026-10-15; repository BSD
notice retained in LICENSE. No vendor implementation code is imported.
