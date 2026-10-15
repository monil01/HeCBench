# ASTA: in-place tiled data-layout transpose

Original `make run` executes **`./main` with no arguments**. Defaults retained:
197 rows, n=35588, super-element size32, ceil(n/32)=1113 columns of super-elements
(padded physical width35616), **7016352 FP32 values**, 16 logical teams,
64 lanes/team, seed5432, **10 warmups +100 timed invocations**. Every repetition
restores the full original input and resets finished flags/head outside timing.
Padding is real initialized input and is transposed too; it is not trimmed.

## Actual source algorithm

This source contains one cycle-following layout-transposition family, not a
stencil, arithmetic transform, reduction or scan. Matrix super-elements follow
the exact original signed-int recurrence
`next = current*A - (A*B-1)*(current/B)`; fixed points are skipped. Each logical
team claims starting indices through the original dynamic atomic head, then all
lanes keep four source-unrolled private carries at offsets tid +k*threads.
All lanes complete backup reads before the finished-flag exchange and writes;
all data carries advance before the next cycle step. The final team queue claims
and finished flags are preserved, not replaced by a generic transpose or cycle
precomputation. The serial atomic order is ascending team, full team-to-completion,
a legal no-overlap schedule. All requested teams still claim the queue.

The OMP source's fourth initial carry incorrectly assigns the thread count.
CUDA unambiguously loads `input[start*b+i]`. That load is restored; it does not
affect the default because b32<threads64, but all four quarters are tested.
The source supports only four quarters: **b<=4*threads**, threads1..256. Reject
invalid/nonpositive/overflow sizes/repetitions, unsupported oversized tile,
unknown/trailing CLI and allocation/evidence failures; do not drop uncovered
positions or invent additional unroll work. Warmup0 is valid; timed repeats>0.
No arbitrary workload cap, generic production algorithm, authored SIMD, threads,
templates, cached production output or precision workaround was introduced.

## Source checks and independent accuracy

`support/common.h` and `support/verify.h` remain byte-identical to OMP originals.
The original native source tolerance remains abs1e-5 OR relative1% acceptance
(fails only if BOTH are exceeded). The serial driver additionally compares ALL
actual bytes against validation-only source CPU transpose on every invocation,
and independently checks every finished flag and head. This validation occurs
outside the timed kernel. The out-of-place CPU array is NEVER used to produce
or reset a kernel result: every original cycle walk runs independently.

`verify.cpp` compares 1501 fixture shapes to the untouched source CPU helper and
an independently expressed flat-destination inverse-coordinate oracle. It covers
all four quarters, non-power-of-two lanes, partial quarters, workers1..256,
identity/square/rectangular/long cycles, padded input, fixed endpoints, exact
queue/flags and gcd fixed-point count, permutation bijection, and raw FP sign/
NaN/infinity/subnormal bits. The source's existing DOUBLE_PRECISION build mode
is tested too; default remains FP32, never FP64 as a workaround.

`ASTA_EVIDENCE_DIR` optionally saves actual input/output/source/finished arrays,
all110 per-repetition exact-match/queue/flag statistics, and shape/count metadata.
Full validation independently checks every value, every original rand draw,
backward-coordinate mapping, finite data, multiset bit-sum/xor/histogram and every
flag. Per-repetition validation proves all10 warmups+100 timed runs actually
completed; it is not inferred solely from a last-output PASS.

```
g++ -std=c++17 -O3 -fno-tree-vectorize -fno-tree-slp-vectorize \
  -ffp-contract=off verify.cpp -o verify
./verify [absolute-standard-evidence-directory]
python3 check.py cli /absolute/main
python3 check.py standard /absolute-standard-evidence-directory
```

Local CMake supports `-DASTA_BUILD_TESTS=ON` for accuracy fixtures. Private
gates.sh and run-standard.sh contain exact build/SAN/native/validation commands,
real exits, runtime/session/PID and source/binary hashes. Native original run
must finish exit0 AND full actual-output validation exit0 before standard PASS.
No GPU execution/race-interleaving/performance equivalence is claimed.
