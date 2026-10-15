# atomicCost scalar CPU reference

## Original contract

Both OMP and CUDA Make recipes execute **`./main 1 10` then `./main 16 10`**.
Metadata16/10 is a focused test, not authority to omit the first Make case.
Fixed length922521600; block256; logical lanes=length/N; each lane updates
its own result by `i%2` for unsigned i from tid*N to (tid+1)*N-1.
Three source families, in order: double, int32, float. Each has distinct
with-atomic and without-atomic kernel bodies. In scalar execution both use
the exact original loop/arithmetic: there is no collision between lanes.

Every variant initializes its **entire array** to zero once and physically
invokes its original body10times, accumulating between calls. There are no
warmups, RNG, external data, barriers, shared reductions, or per-call resets.
Across both full cases:120kernelcalls,110702592000inneradditions and
58810752000logicalslotvisits. No checksums, samples, caches, closed-form
production values, generic solver, new template framework, SIMD or threads.
Existing templates only, separate TU/noLTO; compiler vectorizers disabled.
Compiler's ordinary scalar optimization inside a call is not an authored
algorithm substitution; external calls preserve every physical repetition.

Native byte-for-byte memcmp of complete with/without arrays and all original
labels/PASS/timing semantics remain. FAIL, invalid input, allocation and I/O
failure now propagate exit1. Supported CLI is the advertised N1..16, positive
int repeat. For this particular fixed length **all N1..16 meet source
divisibility and256-lane constraints**. Test-only small callers separately
exercise malformed shapes; there is no runtime reduced-length option.

## Source provenance / precision policy

Full `../atomicCost-omp/main.cpp` and `../atomicCost-cuda/main.cu`, all source
recipes/CMake, metadata and inherited serial inspected before edits. OMP
bodies are preserved with pragmas removed and an explicit unsigned bound cast
for its positive n. CUDA grid/256 lanes cover precisely the same index space.
**P1 initialization:** OMP host memset followed by target map(alloc) does not
publish initial zeros to device; CUDA explicitly cudaMemset-zeroes both
buffers. Serial follows the defined CUDA zero initialization. No claim of
literal agreement with OMP's unspecified initial device bytes or GPU timings.

For N1/10 the full result is0 for even tid and10 for odd tid, in every type.
For N16/10 every value is80. All standard values/additions are exactly
representable; independent math requires exact bits, not a new tolerance.
For larger custom repeats, sequential binary32 unit additions stall at2^24
under nearest/even; they are **not** a final one-shot rounding of an unbounded
sum. Fixtures explicitly demonstrate16777217requested increments ->16777216.
Source int `+= unsigned(i%2)` computes unsigned arithmetic, then assigns to
int (out-of-range conversion is implementation-defined in C++17); supported
host uses32-bit two's-complement projection. Standard maxima80 never reach
this issue. Controlled near-INT_MAX fixtures check source and independent
uint32 ring, without changing production arithmetic or using -fwrapv.
Binary64 remains exact for counts allowed by advertised size/int repeats.
Default rounding/precision, source operation order and native exact byte
predicate unchanged. No hardware CUDA/OMP offload run is claimed.

## Lossless full evidence (<2GB budget)

The six output arrays per case occupy29520691200+1845043200=31365734400
raw bytes, too large for current diskbudget. Optional
`ATOMIC_COST_CAPTURE_DIR=/absolute/existing/directory` writes six files total,
each with two losslessly encoded actual arrays. Encoding is **after timing**:
scan every adjacent pair of actual typed words, memcmp every byte, accumulate
equal-pair run counts, and emit actual pair bytes, never expected values.
Both original shapes have a repeating pair; complete expected capture512bytes
(double96/int80/float80 per shape), not31GB of duplicated raw bytes. If output
is less compressible, additional actual runs are stored without sampling.

Format is native little-endian on this host: magic8 `ACPAIR1\0`, uint32 width,
N,repeat,family(1double/2int/3float), uint64 lane count. For each of two arrays:
uint64 positivepaircount +2*width actualbytes per run; zero uint64 terminator.
Every count/shape/bit and EOF is checked; full CPU/source/independent validator
expands **every logical word**, even though evidence is lossless compact.
Arbitrary-bit mixed-run codec fixtures, truncation/trailing-data and every
header/run/pair field corruption are negative-tested.

## Verification / commands

`make check` never launches standard. It builds Make/standalone CMake and
compares literal source CPU, genuinely independent discrete count/ring/RNE
math, ASan/UBSan, CLI/shape/allocation/open/write/close guards and captures.
Source CPU is mechanically generated from upstream OMP's two unchanged loop
bodies: strip pragmas, rename symbols, add per-type repeat wrappers. It is
compiled separately, never calls production, and all source hashes are
pinned to immutable12f308c775fcbce71701760b69fe11a5f480cde9 for post-commit checks.
Independent expected bits use interval odd counts, wide integers, modulo2^32
and explicit integer-only nearest/even rounding/IEEE encoding. Full actual
validation replays both CPU variants/all three types/all lanes/all10calls,
and checks all5881075200actual outputwords against source and independent math.

Launch original two-case lifecycle ONCE:
`python3 check/run_standard.py` (managed foreground, no detach).
Focused completed receipt/hash/capture verification, no native launch:
`python3 check/run_standard.py --verify`.
Private exact commands/exits/PIDs/freeze/runtime/validation/errors/checkpoints:
`.porting-state/porting_logs/atomicCost-serial/`.
