# atomicIntrinsics serial

## Source contract and policy

Both original OMP and CUDA Make recipes use `./main 27 100`. Metadata has no
test override. This restores inherited serial `10 10` to the original recipe.
Two families, int32 and uint32, each execute **100 reset/correctness calls and
100 cumulative timed calls**, with 134,217,728 logical lanes per call. There
are 53,687,091,200 lane visits and nine operations per visit, no RNG, inputs,
warmups beyond the original correctness calls, or floating-point operations.
No repeats/results are cached. Initial words are
`0,0,-256,256,255,0,255,0,0` (unsigned -256 is 0xffffff00).

Authoritative complete CUDA files: `../atomicIntrinsics-cuda/main.cu`,
`main-um.cu`, `kernel.h`, `reference.h`, Makefile. Full OMP inspection found
only seven fields and five atomic updates followed by separate max/min
reductions; its unchanged nine-field reference reads out of bounds and inc/dec
are absent. The complete CUDA nine-operation family therefore remains the
serial authority; no nonserial source is altered. CUDA/managed drivers have
the same work and values. Lanes `block*256+lane < len` run in ascending order.
Operations are add10, sub10, signed/unsigned max/min index, AND(2*i+7), OR(1<<i),
XOR(i), unsigned atomicInc(limit17), unsigned atomicDec(limit137).
Each operation's final reduction commutes over the lane multiset; inc/dec
operate only on their own word and count, so there is no residual inter-word
or lane-order ambiguity. No shared-memory barriers or random inputs exist.

Two source undefined-behavior issues require an explicit **P1 policy**:

* C++ `(1 << tid)` is undefined for tid>=32. Use unsigned 32-bit shift for
  tid<32, zero otherwise, the NVIDIA PTX `shl.b32` hardware semantics.
  [NVIDIA PTX shl](https://docs.nvidia.com/cuda/parallel-thread-execution/#logic-and-shift-instructions-shl)
  clamps shift counts to register width. This is not claimed to recover the
  undefined C++ expression on every compiler/device; x86 masking differs for
  individual large-index terms (the full original OR reduction still equals -1).
* Timed signed add/sub necessarily overflow after the second cumulative call.
  Addition/subtraction and bit operators use exact uint32 modular words;
  signed max/min keep signed comparison. Decode signed words using an in-range
  int64 subtraction, not aliasing or an out-of-range cast. This models CUDA's
  fixed-width atomic storage, not unbounded mathematical integer sums. At the
  full final stage the unbounded sum is 135,559,905,280; signed decoded sum is
  -1,879,048,192 (bits 0x90000000), which is intentional modulo arithmetic.

These policies remove UB, not precision/tolerance changes; no floating-point
accuracy is asserted. Independent math explicitly checks the ring and signed
ordering. Original native all-nine exact-equality predicate is retained;
its FAIL now yields exit1. CLI rejects invalid integers, zero repeats, and
exponents outside 8..31: these bounds ensure full 256-lane blocks, defined
32-bit index comparisons and source padded-length/native-check agreement.
Kernel fixtures also test zero length and partial blocks directly.

Existing templates are retained, instantiated only in `kernels.cpp`; no new
production template framework, atomics, SIMD or concurrency is introduced.
Separate TU and no LTO prevent repeat-call elimination; vectorizers disabled.
Native timing remains the original cumulative calls only. Optional
`ATOMIC_CAPTURE=/absolute/file` writes all nine correctness and final words
of both types **outside** timing: exactly 144 bytes, no subsampling.

## Verification

`make check` builds the native target, standalone CMake, independently derived
wide128/projected-ring algebra, literal upstream CPU reference in its defined
shift domain and full source-operation CPU loops with the P1 policy otherwise.
Exhaustive small lengths/partial blocks, signed extremes, unsigned alias
inc/dec states, all bit positions, xor four-term cancellation and wide prefixes
are checked. UBSan/ASan, CLI, write/close/open failure, and corrupt captures
are negative-tested. No dynamic allocation is used in the benchmark.

The independent model derives sums from 128-bit counts, extrema from ordered
integer intervals, AND from per-bit interval coverage, OR from finite bit
support, XOR from groups of four, and inc/dec from cycles18/138. It never calls
production to compute expected values. Actual complete 36 fields are compared
against this model and a distinct per-operation source CPU replay (101 calls
for the timed final, not just another run of production).

Run the original lifecycle ONCE with `python3 check/run_standard.py`; use
`python3 check/run_standard.py --verify` to revalidate existing receipts,
hashes and 144-byte output without a native rerun. Private durable logs:
`.porting-state/porting_logs/atomicIntrinsics-serial/recovery/`.
The original failed UBSan/compile/tooling attempts remain recorded there.
