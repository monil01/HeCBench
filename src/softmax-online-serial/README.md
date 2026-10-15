# Serial softmax-online reference

Plain C++17 host translation of `softmax-online-omp`. `make run` executes BOTH
original variants: baseline1, then online2. Each uses8x1024 rows,50257 columns
(411705344 floats), original seed0/libc rand initialization and three sequential
outlier multiplications per row. Repeated outlier indices multiply repeatedly.
There is no smaller native default or repetition cap. Memory is about4.94GB.

Each invocation computes the original higher-precision-sum CPU reference,
checks block sizes64,128,256,512,1024, then physically executes100 timed calls
for EACH of those five blocks. The separate kernel translation unit, without
LTO, keeps repeated external calls observable to the compiler. No cached output,
analytic production shortcut, hidden warmup or loop elimination is introduced.
The original float millisecond accumulation and stdout labels are retained.

Online2 preserves every logical row/lane and barrier phase: lane-private
FP32 online maximum/sum; shared maximum halving tree; aligned per-lane sums;
shared sum halving tree; strided output. CUDA's corresponding kernel3 confirms
these phases; CUDA's differently numbered warp algorithms are NOT substituted.
Baseline1 now lowers original OMP parallel reductions to all logical workers:
contiguous static chunks (first C%block workers get one extra item), FP32
partial maxima, shared halving maximum tree, FP32 partial exponential sums,
shared halving sum tree, and complete output chunks. Original OMP reduction
order is unspecified; this is one explicit canonical worker/tree order, not
a whole50257-element left fold and not CUDA's different warp kernel. A first
full native run exposed flat-fold error0.00118577 on authentic generated rows,
exceeding the unchanged1e-4 check; that failure is preserved, not called PASS.
No bitwise measured GPU/backend equality
is claimed. Production stays FP32; the original CPU reference accumulates its
expf values in double then performs the original FP32 normalization.

`make check` retains2618 source/independent fixture cases and adds100 authentic
failed-row/kind/block regression cases. They reconstruct original RNG/outlier
order for the ten first failure rows, prove the old flat-fold failure, then
require both current variants/all five native blocks to pass unchanged native
tolerance, exact separate source control, and independent wide mathematics.
`./accuracy --regressions V1DIR` additionally checks those rows/reference bytes
against preserved first-run captures. `--preflight-baseline V1DIR` checks every
8192x50257 authentic field/all five baseline blocks before a new standard;
it is correctness-only and does not replace the full505-call native run.
Other retained cases include non-power-of-
two row lengths, partially occupied lane blocks, all blocks1..1024,50257-column
rows, all-equal/asymmetric/very large finite logits, underflow, known1:2:4
probabilities, representable constant shifts, repeated calls, and1million
independently generated glibc RNG words. The correctness-only source interpreter
is separate from the independent long-double log-sum-exp oracle. Per-component
tolerance is the unchanged source1e-4+FLT_EPSILON*abs(expected); the additional
mass invariant uses the runbook default1e-3, fixed before execution. No tolerance
was widened. Native generated inputs are finite. The original masked-reference
skip is retained, but nonfinite produced values are now explicitly rejected.

Optional `SOFTMAX_ONLINE_STATE_DIR` captures full raw input, CPU reference and
each correctness/final-timed output outside timed intervals. Directory must
already exist; I/O errors return nonzero. With both variants the24 files occupy
about39.53GB. `./accuracy --check-dir DIR` validates exact headers/lengths, EVERY
actual input/outlier/RNG value, reference field and all10 output fields per
variant against source FP32 semantics and independent ideal probabilities.
Source replay is once per immutable row/block, NOT an alleged second505-call
timing run. Full native production still executes all505 calls per variant.

Standalone CMake and CTest require only a host compiler. ASAN/UBSAN fixtures
cover all kernel lane/tail families, not the full100-call native workload;
full-sized driver initialization also has a leak-clean deliberate I/O failure
test. Strict CLI rejects invalid variants before large allocation; allocation
failures are checked. No new concurrency, offload, SIMD intrinsics, template
framework, precision upgrade or scientific approximation is used. The existing
source timing/checking templates and MIT license are retained.
