# blockScan: complete canonical scalar CUB API projection

Original Make standard: **`./main 2227104 100`**. All18 cases execute in source
order: three labels, each with1024×1,512×2,256×4,128×8,64×16,32×32
thread×item shapes. Each case does **100 warmup kernels then100 timed kernels**,
each kernel traversing **2227104 real logical blocks**, each block reloading
and scanning its own1024items and storing all1025results.

Total3600kernels,8017574400actual block steps,8210796185600item visits.
The source kernel does NOT use blockIdx: allblocks read the SAME input1024
values `i%17` and overwrite the SAME prefix1024+aggregate slot. This is NOT
permission to dedup/cache the grid. `kernel.cpp` invokes opaque `block_step`
EVERY block, across separateTUs/noLTO/noipa. `block_step` performs all work
before incrementing its real completed-block counter. Completed-kernel counter
increments only after its grid finishes. No abstract work-count substitution.

`block.cpp` models the public API stages explicitly: warp-striped loads into
scalar scratch, transpose to blocked per-thread items, complete load barrier,
per-thread sums/block-wide prefix/local exclusive scan with aggregate, complete
scan barrier, blocked-to-warp-striped stores, then thread0aggregate publication.
All three public algorithm LABELS have the same exact integer API contract.
We do NOT invent different GPU internal raking/memoize/warp algorithms or claim
to reconstruct CUB TempStorage/instructions. Canonical ascending-block order
serializes original overlapping stores; no GPU race/internal ordering or
performance equivalence claim. No CUDA library/header in the host default build.

Public primary references checked:

- [NVIDIA BlockLoad](https://nvidia.github.io/cccl/unstable/cub/api/classcub_1_1BlockLoad.html)
  specifies warp-striped loading transposed into blocked items.
- [NVIDIA BlockScan](https://nvidia.github.io/cccl/unstable/cub/api/classcub_1_1BlockScan.html)
  specifies blocked array ExclusiveSum and block aggregate, with storage-reuse barriers.
- [NVIDIA BlockStore source](https://raw.githubusercontent.com/NVIDIA/cccl/main/cub/cub/block/block_store.cuh)
  specifies blocked-to-warp-striped publication into a linear output segment.

These describe the chosen public API model, not an installed/vendor CUB version
or literal device execution. Original CUDA source and full Merrill/NVIDIA
redistribution notice in LICENSE remain the provenance authority. No OMP or
YAML test metadata for this benchmark was found.

## Host stages and accuracy

All source allocations retained: host input/reference/UNUSED h_gpu, logical
device input/output, and two transient first-warmup copyback allocations for
prefix and aggregate checks. The unused h_gpu stays truly unused/uninitialized;
it is allocated through an opaque host allocator so compiler elision cannot
remove it. Its uninitialized contents are NEVER read/captured. Ordinary host
buffers replace device memory and retain exact source copies. CompareDeviceResults
still uses byte-exact memcmp of first-warmup prefix and aggregate. Additional
recording does not change source predicates. NumericalFAIL, allocation and I/O
errors now return nonzero rather than source's unconditional success exit.

All data are source-generated deterministic `i%17`; no RNG/external dataset.
Aggregate8166 and all partial/subset sums in native cases are safely int32.
All18 shapes use int32 arithmetic, no precision/tolerance/wrap workaround.
Original float timing expressions and stdout labels/36native PASS checks retained.

`make check` runs ONLY bounded grids1,3,7 and a257-block runtime diagnostic,
all18 source shapes and all100warmups, NOT the original large standard. It checks
literal original CPU Initialize against independent exact periodic formula
P(n)=136floor(n/17)+r(r-1)/2, r=n%17; independent wide prefix sums and finite
differences; complete first/final-warm/timed arrays; actual counter receipts;
warp/block bijections and per-phase traces on nonuniform asymmetric, negative,
constant, descending and boundary-impulse fixtures. Source/reference is not
production called twice. CMake independently builds both native and checker;
ASan/UBSan/leaks covers all actual1024-item shapes/phases and complete captures.
CLI/allocation including unused h_gpu/two copybacks/I/O/corruption guards included.

## Actual capture and lifecycle

`BLOCKSCAN_CAPTURE=/path/file` enables untimed whole actual fields:

- 8native-endianuint64 header words: magic0x424c4b5343414e31,version1,grid,
  repeat,100warmups,18cases,TILE1024,7172payloadintwords/case.
- Each case has15uint64metadata words (see CaseMeta in block.hpp), including
  REAL captured block/kernel counters at firstwarm/finalwarm/finaltimed and
  actual unused-host allocation status, not expected-counter placeholders.
- Each case has input1024,hostreference1024,deviceinputcopy1024 and four1025
  arrays: warmfirst output, both actual first CPUcopybacks concatenated,
  finalwarm output, timedfinal output. Total518608bytes for all18cases.

These are actual phase-boundary states, NOT an8trillion-element intermediate
history. Sourcefullwork is established by opaque loops/real counters/provenance,
not by pretending each intermediate state was captured. Snapshots never replace
any kernel/block/iteration, and recording is outside timed regions.

`standard.py` launches original **Make ONCE in managed foreground**, without
timeout/cancel/detach/reduction, freezes source/objects/binaries/oracles, records
real PIDs/logs/exits/runtime, then automatically verifies the completed full
actual capture with Make, CMake and SAN checkers and rechecks frozen hashes.
CMake full ORIGINAL native is intentionally NOT launched: repeating this
multi-hour full workload is not authorized/required; CMake bounded native and
full actual-capture checker are explicit independent gates instead.
Do not rerun/rebuild/edit any frozen live job; root owns review/commit/monitor
handoff. Budget100MB; complete artifacts forecast~22MB. PRNA exclusive3.5GiB
reserve and1GiBcushion preserved. No global tracking/staging/commits/otherports.
