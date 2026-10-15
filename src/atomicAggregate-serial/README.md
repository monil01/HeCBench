# Warp-aggregated increment serial reference

Original `./main 1000`,65536 blocks,256 lanes/block, ds32,16,8,4,2,1.
Each case performs all1000 cumulative kernels (no warmup/reset), every block
and its eight warps. Each warp forms full32-lane pointer-equality membership,
chooses the first member/leader, reserves popcount(mask) values once at that
leader, broadcasts the old value and adds each lane's exclusive member rank.
The old serial plain per-lane increments and recipe1 omitted these stages.
No input/membership/result caching, kernel collapse, threads, templates or
handwritten SIMD/atomic intrinsics. Grouping and popcounts use plain scalar
unsigned bit operations. Opaque separate block/warp TUs without LTO/noipa
retain every physical block-warp step. A warp counter is inside timing.

This models the public modern MatchAny API, not CUDA hardware instructions or
the legacy CC<7 shuffle/ballot fallback instruction sequence. [NVIDIA documents
the mask membership contract](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-match-functions).
Canonical ascending block/warp/leader order is one legal serialization; it is
not GPU memory-order, concurrency, returned-ticket scheduling or timing parity.
The source discards tickets; we retain the last warp's tickets per kernel as
additional accuracy evidence without changing state-update semantics.

P1: native32-bit atomic words are explicitly represented as uint32 with modular
addition, including return tickets. Original host `int` expected-value arithmetic
overflows for default ds4,2,1; ordinary host `1<<31` is also undefined. Exact
native validation uses the explicitly derived32-bit expected WORD instead of
claiming to reproduce compiler-undefined C++. No storage width or tolerance is
upgraded: comparisons remain exact. Independent wide counts, wrap counts and
signed decodes are reported separately. ds1 fullwide is16777216000, not an
exact representable positive int32. Correct modulo32 output is not a claim of
unbounded positive-integer arithmetic accuracy. The public atomic API reads,
updates and returns the32-bit word; source widths remain unchanged.

Logical host/device storage uses fixed32-word stack buffers with ds active
words; unused slots are neither read as inputs nor claimed as source fields.
Input active words start atzero and accumulate. Optional capture snapshots
occur outside split per-kernel clocks; production includes all matching,
reservation, broadcast and return-rank work. CPU clocks/counters/observation
costs are not GPU-comparable timings. Original total-time/PASS labels remain.

`make`, `make run`, `make check` use host C++17. Standalone/parent CMake targets
are atomicAggregate-serial and atomicAggregate-accuracy. Positive repeat<=INT_MAX
is required. `AGG_CAPTURE=/absolute/new/file` exclusively records all actual
initial words, every kernel's cumulative state, every last-warp32ticket field,
shape and call sequence. `AGG_COMPARE=file` repeats production and fully compares
each actual byte with the same evidence, never supplying production data.
These modes are mutually exclusive, native-endian uint32, capped at100MB.
No sampling/regenerated expected captures or intermediate-warp history claim.

`./accuracy capture` independently checks exact uint64 event totals modulo32,
last-warp ticket bases and address-member ranks for every actual kernel.
Fixtures separately replay unaggregated lane RMWs and check every intermediate
state/return word and guards for all ds1..32 (including nonpowers), zero and
signed/unsigned-wrap boundaries. These mathematical oracles are never used as
production. Sanitizers/CMake/CLI/capture-corruption and frozen-source proof are
recorded privately. Verifier-only source_control.cpp compiles the original
host expected expression with explicit -fwrapv, comparing its bits with the
independently derived wide ring result. This does not claim unflagged
compiler-undefined C++ equivalence.
Actual original1000 Make work is required before commit;
bounded CMake/SAN and full artifact checks do not claim1000 native SAN coverage.

Modified2026-10-15 from read-only atomicAggregate-cuda; repository BSD license
retained. No actual GPU execution, instruction-count or bandwidth claim.
