# Serial warp-vote reference

Build/run the original workload with `make && make run` (10,000,000 repeats).
`make accuracy && ./accuracy --fixtures` runs bounded mathematical fixtures.
Standalone CMake: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`,
`cmake --build build`, then `build/vote-serial 10000000` and
`build/vote-accuracy --fixtures`. No accelerator toolchain is needed.

The CUDA source's four 32-lane groups (128 logical threads) execute ANY and
ALL separately. Each has 10 million warmup and 10 million timed iterations.
The third case has three 32-lane groups, with distinct ANY and ALL collectives,
10 million warmup iterations, the original 288-byte zero reset, and 10 million
timed iterations. There is no RNG. All original input patterns, output labels,
native helper checks and exact integer/Boolean comparisons are retained.

Each CPU iteration calls an opaque, non-LTO translation unit; GNU builds also
use `noipa`. Each collective publishes all 32 predicates into volatile scalar
scratch, performs a 31-combine reduction, and publishes all 32 return values.
Mixed ANY and ALL evaluate their predicates separately. No warp-result cache,
collapsed repeats, authored SIMD, threads or atomic builtins are used. This is
a serial API-semantic model, not a reproduction of GPU instructions, scheduling,
concurrency or performance. Its canonical scalar reduction tree is not claimed
to be a GPU implementation detail.

One full run executes 60,000,000 CPU iteration-step calls, 280,000,000 logical
32-lane collectives and 8,960,000,000 logical lane-vote participations. These
are not hardware instruction counts. The scalar model performs 8,680,000,000
binary reduction combines, plus predicate, broadcast and output stores.

The source leaves 64 mixed warmup `offset+2` bytes unwritten and does not
observe them. This CPU port initializes hidden warm storage to zero (P1), but
never reads or captures those 64 slots during warmup and makes no parity claim
about their undefined GPU values. After the actual pre-timed zero reset,
false ALL branches still perform **no store**; their zero values are verified.
Unsigned 32-bit mask shifts define the lane-31 math without signed-shift UB.
`reference.h` and `LICENSE` are unchanged NVIDIA source files.

Optional `VOTE_CAPTURE=/new/path ./main 10000000` records actual input, first
complete defined state per phase, actual reset bytes, native errors and
completion counters. Every subsequent iteration's whole defined state is
bit-compared before lossless aggregation; this is not sampling. No captured
value is used to compute production results. The 64 unobservable warm bytes
are excluded. There are 1,024 unique defined post-step fields across phases,
and 10,240,000,000 actual field observations per full run. A full capture is
6,348 bytes and is opened exclusively, refusing overwrite.

`./accuracy --validate /actual/capture` checks the full repeat ledger, source
scalar OR/AND oracle, original native helpers and independently constructed
32-bit masks/popcounts, complement/De Morgan identities, all lanes and reset
semantics. Fixtures cover 65,536 extended 16-bit patterns, all single-true and
single-false lanes including lane 31, empty/full masks, non-Boolean inputs,
asymmetric mixed warps, guards, immutable input and poisoned false branches.
No GPU run or measured GPU parity is claimed. Validation is exact, with no
floating-point tolerance. Timing retains the source seconds label and float
conversion: normal runs time entire timed loops; capture runs sum per-step
CPU clock intervals to exclude observers/I/O. Neither is GPU kernel timing;
per-step clock overhead remains in capture timings. Layout checks require
32-bit unsigned/int and one-byte bool in this build context.
