# compute-score serial repair

Plain C++17 scalar restoration of the actual OMP two-stage scorer, not a
generic ranker. Build true translation units `main.cpp`, `options.cpp` and
`score_kernels.cpp`; existing options/storage templates retained, none authored.
No OpenMP stubs/runtime, authored SIMD/intrinsics, threads, offload or GPU tools.

```
make
make check
make check_state
make run
```

Original `make run` is **`./main -p=1000`**, default262144documents. Default
without -p remains100. Optional -n/-p retain source Options syntax; invalid
nonpositive/out-of-uint32/guaranteed-padding-overflow values now fail before
allocation/work. Allocation failure is explicit. No standard input/repeat caps.
Do not duplicate a standard already running; inspect private checkpoint.

## Actual compiled stages

Exactly seven active runtime index calls, not27. `NUM_THREADS_PER_WG=64` and
`MANUAL_VECTOR=8` yield **8 actual workers/team**, each handling8 scalar entries
from EACH of2streams,64entries/stream/128entries/team. All eight partials are
available before the source barrier-separated left-associated sum. uint64 total
splits into high/low uint32 arrays; second stage inclusively reduces each
document's packed first/last group range. Every team/worker/document executes;
the original manual arrays remain scalar, including CUDA's two ulong4 loads
lowered as the same eight ordered scalar additions.

No alternative score variants exist in these compiled sources: compute,
per-document reduction, source mulfp, and separate source CPU verification are
all preserved. Source mulfp uses low20 weight bits and bits24..39, uint32 products
then uint64 recovery; bits20..23 and>=40 are ignored. It is NOT generic weight
times frequency. Source CPU ordinary multiply happens to agree for generated
weights0/10; edge fixtures test the actual bit-hole/product-wrap semantics.

Two stages remain inside every original repeat, in a separate kernel TU without
LTO, with no cached results, skipped padding or convergence/repetition shortcut.
Original timing excludes setup, source CPU verification, dump and offline math.
All source unsigned widths/order are retained (LP64 uint32/ulong64 host).
Original output labels/counters preserved; actual FAILED now returns nonzero.

## Generated data and exact validation

No external input/data download: preserve source `srand(2)` Gaussian polar
rejection lengths (mean350/sigma100/min10),128entrypadding, independent MWC
states1/1, interleaved two-stream draws, odd last word onlystream1, sentinel
0xffffffff,24bitword/8bitfrequency packing,2^24entrydictionary,16384profiledraws
AFTER every word, two19bit Bloom positions (id/32,id%524288) in16384uint32words.
Duplicates overwrite10, not accumulate. Source unsigned mask spelling avoids
signed shift ambiguity without changing a bit. Generated corpus is authentic,
not synthetic replacement input.

On this host original full data is108236928padded/91562463real terms,
845601groups/6764808workers,262144docs. MWCdraws183141310, normal rand draws
667646,8duplicate profile draws; final MWCstates156278522/283015753. Every repeat
visits all padded entries; original1000rep work is108236928000entries plus
845601000group reductions across262144000document reductions.

`accuracy.cpp` compares literal CUDA-body CPU lowering (`source_cpu.h`) and
independent bit contributions/filter/carry/overflow/range math, known Bloom
false positives, sentinel handling even for live last-dictionary weights,
zero/max frequencies, high-weight holes, guard arrays, tail document counts,
and full actual845601teamshape known1920/group. 22023010checks /
6776232observedworkers, including all6764808full-shape workers once.

Optional `SCORE_STATE_FILE=/absolute/owned/path` emits ALL actual generated
input/partial/score arrays AFTER original timing and native source verification.
`./check_state actual.state` independently replays corpus lengths/RNG and profile,
checks all dictionary/Bloom/input/meta entries, every partial by direct membership
math, every document by unpadded dictionary lookup (no production Bloom/mulfp),
then all partials/scores by separate literal-source CPU compute/reduction.
128032469fullactualarraychecks on originalfullcorpus; native counters
412852accesses/323606falsepositives independently match. This checker includes
NO production driver/generator/kernel routine. All integer comparisons exact;
source tolerance0, no widening or arbitrary floating score tolerance.

CMake: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`, `cmake --build build -j2`,
`ctest --test-dir build --output-on-failure`. Unsuppressed ASAN/UBSAN covers
full-shape known-count/source math suite and actual complete original generated
corpus/array pipeline at repeat1. Native/CMake/SAN581335848byte states exact;
non64doc-tail257/repeat3 +16903454independentarraychecks and10negativeCLI cases
pass. Explicit diagnostic corrupted-result probe confirms real FAILED returns1.
This is NOT a full1000repeat SAN claim. Full original1000 native status/real exits,
actual post-native numerical gate and freeze hashes live in private checkpoint.

GPU unavailable: read-only source audit + CPU-source comparisons, NOT measured
GPU match/timing. Host libc rand controls corpus reproducibility; no cross-libc
RNG-equivalence promise. Non64 doc tails use original OMP all-document loop;
CUDA floor(n/64) launch would omit tails, irrelevant to original aligned standard.
