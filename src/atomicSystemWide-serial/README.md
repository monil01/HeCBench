# atomicSystemWide: defined sequential word-state projection

This is a plain single-threaded CPU reference for the original CUDA source,
**not a system-wide atomic, migratable-memory, concurrency or GPU-performance
test**. No atomic builtins, threads, authored SIMD, new template framework,
GPU toolchain or nonserial sibling include is used. Original NVIDIA notice
and license provenance are retained in [NOTICE](NOTICE) and [LICENSE](LICENSE).

## Exact original work and selected order

`make run` executes `./main 1000`. The argument is the number of inner calls
per logical tid, **not** an outer benchmark repeat count. Original geometry:
64 blocks of256 logical GPU lanes, tids0..16383; CPU logical tids16384..32767.
There is no RNG, dataset, warmup, reset between phases or reduced grid.

The selected canonical order is ascending GPU block/lane/tid, completing all
1000 inner calls for each tid, followed by ascending CPU tids with their1000
inner calls. It is an abstract source-compatible serial order, not a claim
that it reproduces an actual CUDA/SIMT hardware schedule. Real exchange and
CAS results are not unique under concurrent interleavings.

Each inner call executes exactly these eight ACTIVE source families, in order:

1. add10 to word0;
2. exchange word1 with tid;
3. signed maximum of word2 and tid;
4. signed minimum of word3 and tid;
5. compare-and-swap word6, expected tid-1, desired tid;
6. AND word7 with2*tid+7;
7. OR word8 with the selected32-bit shift term;
8. XOR word9 with tid.

Source increment/decrement families are commented out. **Words4/5 stay0**;
no inc/dec operation was added. Initialization is ten zeros with words7/9
set to0xff. For standard1000, each phase has16,384,000 step visits and
131,072,000 logical source-op invocations; total is32,768,000 visits and
**262,144,000 logical source-op invocations**, not hardware-instruction counts.
Separate translation units and no LTO preserve the full loop/call structure;
production contains no authored closed forms, cache or repeat collapse.

GPU max/min are direct sequential signed comparisons. CPU max/min retain
the original expected-load / compare-and-swap / returned-old **do-while**
stages and retry condition. With no interference each actual loop has exactly
one attempt. Expected, desired, returned-old and attempt count are retained,
as are exchange/direct-CAS observations and complete before/after ten words.
Default post-step observer is a no-op; private source/math auditing replaces
only that observer and checks every actual observation online. No multi-GB
per-step trace files are necessary. Audit timing includes validation overhead;
even ordinary timing measures this serial projection, not system-memory atomics.

## P1 defined word/shift policy, especially the CPU projection

Storage is fixed uint32 words. Signed comparisons decode into an in-range
int32 using int64 subtraction for the high half, not aliasing or an
out-of-range cast. Standard add result327,680,000 fits signed32; unsigned
modulo2^32 arithmetic defines custom loop/initial-state overflow if needed.
It is not an unbounded integer sum or a claim to reproduce undefined signed
C++ overflow. The native expected add uses the same explicit word projection.

Original C++ `1 << tid` is undefined for tid>=32 (and signed bit31 is unsafe).
This port selects unsigned shift for0..31 and **zero for tid>=32**, consistent
with [PTX shl.b32](https://docs.nvidia.com/cuda/parallel-thread-execution/#logic-and-shift-instructions-shl)
clamping at register width. This is the already-reviewed atomicIntrinsics
policy. It is applied to the CPU terms as an **explicitly selected projection**,
NOT a claim about literal undefined C++, x86 masked shifts or the original
CPU compiler. Individual high-tid CPU terms would differ under x86 masking.
The full original OR still becomes all32 ones because GPU tids0..31 supply
every bit, irrespective of excess-shift terms. GPU unavailable: complete
read-only CUDA audit only, no literal GPU or concurrency runtime parity claim.

## Native predicates and actual fields

Original native add/max/min/AND/OR/XOR equalities and exchange/CAS membership
in `[0,32768)` are retained. Neither exchange nor CAS is changed to a unique
canonical-result predicate. Disabled4/5 remain ignored by the native verifier
(whole-field audits nevertheless check that production never changes them).
The source XOR verifier visits each tid ONCE, unlike repeated production.
For the actual32768-tid range its aggregate XOR is0 for either inner parity;
small custom helper ranges can expose this source verifier quirk, which is
tested and not silently fixed. Malformed/nonpositive/overflowing loop arguments
and I/O errors return nonzero; no fabricated PASS label or device-capability
message is emitted. Completion keeps source `returned OK` / `ERROR!` semantics.

Canonical standard phase states, shown as signed decoded words0..9:

```text
initial: [0,0,0,0,0,0,0,255,0,255]
GPU:     [163840000,16383,16383,0,0,0,16383,1,-1,255]
CPU:     [327680000,32767,32767,0,0,0,32767,1,-1,255]
```

Source CPU replay mechanically extracts all eight active call sites per phase,
preserves CPU max/min do-loops, substitutes plain primitive models, and makes
only the declared signed-word/shift projection. Independent wide/ring sums,
bitset support/intersection, XOR prefix/parity, extrema and schedule-reachable
CAS/exchange models check all actual before/after words and CAS observations;
no production helper generates those expected mathematical values. Exhaustive
small permutations, word extremes,31/32 shift boundaries, lanes/tails, native
range acceptance/failure and disabled-slot cases supplement the full standard.

Optional `ATOMIC_SYSTEM_STATE_FILE` captures all30 actual initial/GPU/CPU words
plus96-byte geometry/actual-counter header:216 bytes, outside timing. An absent
file is created exclusively; an existing file is compared fully read-only,
never fed into production. Full standard Make, CMake, source/math audit and
SAN must complete with actual exits; private receipts/checkpoint record those
gates, and this algorithm description alone does not assert a pending gate passed.
