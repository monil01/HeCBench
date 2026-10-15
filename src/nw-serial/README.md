# NW scalar host numerical reference

Read sources: complete OMP driver/kernel, CUDA kernel1/kernel2/driver,
`../nw-cuda/reference.h`, all original recipes and history. The existing serial
tile/lane barrier translation was already numerically correct. It is retained
verbatim in `kernels.cpp`, separately compiled with no LTO. Standalone host CMake
replaces the copied MODEL omp helper. No shared/nonserial code is modified.

## Original standard authority and work

`make run` remains **`./main 16384 10 100`**. CUDA, alternate OMP recipes and
the original OMP recipe before commit `2aacb0313` agree. That later CPU-offload
workaround changed only the primary OMP recipe to `1024 10 10`; it is not a basis
for reducing this serial benchmark. `benchmarks.yaml` has no NW test metadata.

Dimension means sequence length n, with actual `(n+1) x (n+1)` int32 matrices,
not a repetition count. Penalty is 10. The last argument gives 100 TIMED full
matrix executions, in addition to **100 physical warmups**. Every execution
performs upper-left and lower-right tile wavefronts, without resetting/caching
interior results. At n=16384, BLOCK_SIZE=16:

- 1,024 x 1,024 logical tiles per execution;
- 2,047 external stage calls per execution, **409,400 calls total**;
- 16 logical lanes per tile, all source local reference/border publications;
- all 16 growing and 15 shrinking shared-memory anti-diagonals/barriers;
- 256 score updates and output stores per tile;
- **53,687,091,200 physical DP-cell updates** over all 200 executions.

The exact original int32 max/substitution/gap operations, row-major global and
local layouts, border penalties, BLOSUM62 24x24 source table, source `srand(7)`,
all n column draws then n row draws (`rand()%10+1`), native original CPU `nw_host`
full-matrix memcmp, and FP32 timing-expression rounding are preserved. Native
numeric accuracy is exact, with no tolerance. Production uses no generic row-DP
replacement, alignment library, authored SIMD, concurrency, new templates,
precision changes or reduced work. Auto loop/SLP vectorization is disabled.

## Optional source traceback: explicit limitations

Existing serial Make's default `-DTRACEBACK` is retained; CMake defaults ON too
(`NW_TRACEBACK=OFF` is verified to leave ALL numeric fields unchanged). Source
traceback starts at `(n-1,n-1)`, not the final `(n,n)` cell, uses LIMIT=-999,
three sequential adjusted-score-to-value mappings and value-equality ties.
Those peculiar defined choices are preserved, **not redesigned into a biological
alignment solver**. Independent validation compares every printed legacy score
and separately verifies a true Bellman-optimal path from the final matrix cell.
Any non-Bellman legacy steps are reported, not hidden as physical accuracy.

Portability policy P1: original reference first row/column were uninitialized,
unused by DP, but read by optional traceback. Only those borders are defined
zero; no actual DP score changes. The source comma loop could ignore a negative
row and read out of bounds after an invalid sentinel tie. Both indices/progress
are guarded, and such a legacy move fails explicitly instead of inventing a
different path. IO failures are checked. Negative fixtures exercise this hazard.
No source GPU run or cross-platform libc RNG portability is claimed.

## Verification and full evidence

```
make
make check
cmake -S . -B build && cmake --build build
python3 check/run_standard.py
```

`make check` NEVER launches the full standard. It verifies original CPU helper
and independently computed longest-path costs at every point of every selected
whole wavefront array, repeated states, exhaustive tiny binary-prefix path
enumeration, lane-coordinate bijection/publication, source scoring data/known
entries, all 32,768 raw standard RNG draws via an independent additive generator,
default/8/32 logical widths, original legacy traces and invalid-sentinel guards,
ASAN/UBSAN, CMake ON/OFF, CLI, allocation, IO and corruption guards.
Fixture sizes/repeats are explicitly named and never presented as full standard.

Optional `NW_CAPTURE=/existing/empty/directory` records complete actual data
outside timing with exclusive creation and checked IO. At full standard:

- `final.i32`: every actual DP cell, 1,073,872,900 bytes;
- `reference.i8`: every actual substitution int losslessly packed after a range
  check, 268,468,225 bytes (including zero-defined borders);
- `sequences.i32`: all 32,768 actual generated sequence symbols, 131,072 bytes;
- `initial.sparse.i32`: four-int header `(stride,penalty,repeat,BLOCK_SIZE)`, both
  actual int32 border vectors including origins, and a proven-zero interior:
  131,096 bytes. EVERY omitted zero is checked, so this is lossless, not sampling.

Total **1,342,603,293 bytes**, below 2GB; no duplicate huge source output file is
needed because native original `nw_host` already compares every cell exactly.
Independent full verification reads ALL captures, independently certifies RNG
and substitution construction, computes every cost with rolling-row longest-path
math (test-only int64 oracle), and checks every legacy printed trace value plus
optimal-path score conservation. No production algorithm is reused as an oracle.

The managed foreground one-shot runner freezes sources/binaries/original helper,
records real standard/log/time/PIDs/exits and runs independent validation only
after actual native exit0/PASS. Do not remove its `standard.started` duplicate
guard. Full evidence lives in `.porting-state/porting_logs/nw-serial/`.
Non-launching review after actual completion:

```
python3 check/run_standard.py --verify
```

Additional CLI guards reject malformed/nonpositive/overflowing arguments and
dimensions not divisible by16 and BLOCK_SIZE. The source int index/score domain
is checked before allocation; there is no artificial workload cap. Native FAIL
now returns nonzero instead of the source's misleading unconditional return0.
