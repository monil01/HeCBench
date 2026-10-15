# addBiasQKV — scalar serial reference

`make && make run` executes the original no-argument CUDA driver's **single**
case: batch8, sequence1024, hidden768, heads12, size/head64, repeat1000.
Each of 1000 warmup and 1000 timed kernel calls actually processes all
18,874,368 FP8 words. Total: 2000 physical calls, 9,437,184,000 four-word
logical lanes and 37,748,736,000 processed words. No input/result cache,
lookup of transformed pairs, dropped repeats, or reference dispatch in kernel.

The explicit CUDA grid/block projection uses block.x=valid word (batch/seq),
thread.z=Q/K/V, thread.y=head, thread.x=four-word group. It loads FP8 E4M3FN
bytes, converts to BF16, rounds input/output scales to BF16, then separately
rounds multiply/add/multiply to BF16 and converts back to FP8 E4M3FN. Input
layout `[word,3,head,size]` becomes `[word,head,3,size]`. Original scalar
conversions and `std::mt19937(123)`/uniform-float distribution are retained.
All current source values are finite; no precision/tolerance/model exception.
Production is a separate opaque TU with noLTO/noipa and scalar compilation.
This is not a claim about GPU scheduling, vector instructions, or performance.

The unchanged source CPU reference (only its OpenMP pragma removed) traverses
w,c,h,i separately and byte-compares output. A genuinely independent oracle
uses long-double finite lattices, nearest-even rounding, inverse output
coordinates, and its own MT19937 recurrence/uniform-float stage reconstruction.
There is no tolerance: native/source comparisons are exact typed words.
Ideal unquantized bias addition is NOT the benchmark mathematical model; the
prescribed FP8/BF16 rounded stages are tested instead. Fixtures include all
256 FP8 decodes, all65536 BF16 decodes, midpoints, asymmetric heads/sequences,
guard regions, finite overflow/saturation, signed zeros, and tail geometries
that satisfy the actual CUDA four-item lane contract. Invalid tails reject.

`python3 check.py` performs bounded gates, fullshape one-call source/math
diagnostic **in memory**, standalone CMake, owned parent-add_subdirectory
CMake, ASan/UBSan/leaks, CLI/alloc/IO and corrupted-artifact controls.
`standard.py` launches original Make once, freezes source/binaries, records
real exits, then checks the entire actual artifact with Make/CMake/SAN
independent checkers. No full CMake1000 duplicate workload is launched.
Root reviews and commits; workers do not stage/commit/push.

Optional five positive CLI arguments retain the inherited bounded testing
interface. No arguments always means the full original case. Invalid source
geometry, oversized logical GPU block, or signed source index overflow reject.
`ADDBIAS_CAPTURE` writes header/counters/scales, full host input, host BF16
bias, copied device input/bias, warm-final, timed device-final, copied host
output and original CPU output. Six complete FP8 arrays, two BF16 arrays:
113,255,520 bytes at standard shape (including both copied device scales).
These are boundary states, not a claim
to retain every intermediate of 37b processed words. Counter increments occur
only after real lane work. Copies and capture are outside timed kernel calls.
At most200MB owned home artifacts, preserving PRNA3.5GiB +2GiB headroom.

`ADDBIAS_FAIL_ALLOC=1..10` exercises allocations (10th only with capture).
Capture-open/write/close errors return nonzero. Make, standalone CMake, and
parent inclusion build host-only without sibling nonserial dependencies.
Upstream copyright/license notice is retained in source and LICENSE.
