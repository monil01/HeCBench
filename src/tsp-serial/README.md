# Serial 2-opt TSP

This is a scalar translation of the OpenMP random-restart 2-opt hill climber,
not a different TSP solver. The original workload is:

```sh
make -C src/tsp-serial
make -C src/tsp-serial run
# ./main ../tsp-cuda/d493.tsp 24 100 from the serial directory
```

The authentic read-only input contains 493 cities. `24` means restart teams,
each with the source-tuned 128 logical lanes; `100` means physical solver
invocations. Every invocation copies the coordinates, initializes each team's
original bid seed, performs all 492 LCG draws/shuffle operations, and runs all
hill-climbing iterations to termination. No tours or distance tables are cached.
The unsigned LCG, fixed city zero, tiled descending pair search, lane-private
minima, tree reductions, segment reversal, and final lane-strided sums are kept.
Source barriers become complete sequential phases. Separately typed storage
avoids the original int/float allocation aliasing. All workspaces are allocated
before timing. Optional `TSP_CAPTURE=/absolute/output.bin` records every physical
call's full coordinate tours, terminal seeds, lengths and climb counts after
timing; it does not skip work.

The distance is **int(sqrtf(dx*dx+dy*dy))**, not TSPLIB nearest-integer rounding.
Coordinates and operations remain binary32. FP contraction and compiler
vectorization are disabled. Original OpenMP/CUDA Makefiles enable fast math;
this reference uses the explicit scalar source operations, not an assertion of
identical approximate device square roots or measured GPU parity. Independent
checks report differences from floor(real Euclidean distance), without changing
the source metric or loosening any test. No global optimum is claimed.

Source equal-minimum lane writes are a race. Ascending scalar publication picks
the highest tied lane, one permitted source winner; a GPU may choose another
tour. OpenMP best/climbs reset before every call. Its 100 calls and timing quirk
(skip first sample, divide by 100) are retained. CUDA instead executes 101 calls
including its warm-up. A single-call timing therefore has zero accumulated time
and infinite throughput, as in the OpenMP formula. CPU timing is not GPU timing.

The native `PASS` interval [35002,38000) is specific to d493, not a general input
accuracy test or proof of optimality. Arguments must be positive integers.
Bounded parsing rejects malformed/truncated input, nonfinite/extreme coordinates
and nonsequential city labels rather than allowing source out-of-bounds access.
If binary32 RNG rounding yields an out-of-range shuffle index, the port reports
an error rather than reseeding or clamping it; the standard seeds are checked.

## Validation

```sh
make -C src/tsp-serial accuracy check
bash src/tsp-serial/validate.sh
# Once only, after freezing source and finishing bounded gates:
bash src/tsp-serial/run_standard.sh
```

The full run's private logs/capture are under
`.porting-state/porting_logs/tsp-serial/`. The runner refuses a second launch
when `full.once` exists and records actual native/accuracy exits and SHA-256
freeze checks. Do not remove its guard to duplicate an active standard run.
`accuracy input capture` recomputes every captured physical call using a separate
source-CPU direct pair traversal with the same specified race resolution; it
compares every tour coordinate, length, terminal RNG state and climb count
exactly. The reference is source-derived, not an independent optimum oracle.

Independent checks cover coordinate multiset permutation/closure/fixed city,
all edge lengths, the entire terminal 2-opt neighborhood, staged binary32
distance for every city pair, and a separate long-double Euclidean assessment
on the loaded binary32 coordinates.
Known rectangle tours, coincident-city ties, all 24 orderings of a five-city
fixture across six lane geometries, direct-reversal delta identities, and all
standard LCG states using 64-bit modular arithmetic provide controlled checks.
Optimum assertions apply only to the known rectangle and exhaustive five-city
fixtures. These tests
do not prove a global optimum for d493. Bounded ASan/UBSan, CLI rejection cases,
standalone CMake/CTest and a no-parallel-runtime source audit are also provided.
Build CMake independently with `cmake -S src/tsp-serial -B /tmp/tsp-cmake`,
`cmake --build /tmp/tsp-cmake`, then `ctest --test-dir /tmp/tsp-cmake`.

The original Texas State University copyright and redistribution conditions
are retained in the source and derived validation files.
