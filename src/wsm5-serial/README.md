# WSM5 serial reference

This port serializes the original OpenMP WSM5 column kernel, with the CUDA
implementation inspected as additional source material. It preserves the
microphysics stages, coefficients, arithmetic order and internal time steps.

## Original workload

`make run` executes `./main 10`. Each of the ten physical calls allocates and
initializes all 15 arrays to the original value `0.001`, runs the kernel with
`delt = 10` seconds, computes the rain/snow checksums, then frees the arrays.
There is no RNG or external data. These are ten fresh-input experiments, not
a continuously integrated 100-second trajectory.

The native grid is 60 × 46 horizontal columns with three active vertical
levels, compiled with `MKX=4`. All 48 logical teams and their 64 lanes are
visited: 3,072 logical tasks, of which the original boundary guards admit
2,760 columns. Each column executes every original cloud and sedimentation
minor step. There are no shared cross-column barriers or reductions.
The three-dimensional layout is `i + nx*k + nx*nz*j`; surface arrays use
`i + nx*j`.

## Undefined-source policy and numerical limits

Both original models read `fallc_k` and `fallc_kp1` before initialization.
This port explicitly starts those ice-flux empty sums at `0.f` once per cloud
minor step. The source comparison makes the same definition. Bitwise equality
to arbitrary uninitialized original register contents is neither meaningful
nor claimed. Other legacy flux bookkeeping and rate expressions are retained.

State and rates retain their original float storage, while the original
unsuffixed constants and derived double coefficients retain their mixed
precision. No fast-math, precision substitution or tolerance change is used.
Keep the original `<math.h>` header context: on the tested compiler,
unqualified `abs` in these expressions resolves differently with a
`<cmath>`-only translation unit. An initial validator mismatch from that header
difference was corrected without changing production arithmetic.

The original source assumes an initialized vertical level at index 2 in its
warm-snow calculation. Native three-level and tested three/four-level columns
with `MKX=4` satisfy that assumption; arbitrary one-level use is not supported.
The constant native initialization is an extreme synthetic stress input,
not representative atmospheric data.

## Validation and its scope

The complete ten-call native run captured every field after every timed call:
96,600 float values per repetition, 966,000 values overall. A separately
scheduled, literal-source CPU adaptation recomputed every column and internal
step afresh for all ten repetitions. Every captured value matched bit-for-bit;
all values were finite, read-only fields were unchanged and canaries passed.
This comparison has no numerical tolerance and does not reuse a representative
column or cached expected result.

The independent fixture suite has 24 cases: eight modes on grids 1×1×3,
9×10×3 and 11×7×4. It covers dry equilibrium, condensation, complete cloud
evaporation, homogeneous freezing, warm ice melting, rain/snow fallout and
mixed-phase inputs. Controlled cases use independent long-double saturation,
heat-capacity, latent-heat and fall-speed calculations, phase moisture balances
and one-step column transport/precipitation balances. Mixed-phase cases check
source equivalence, finite/nonnegative results and storage invariants rather
than supplying an independent complete weather solver. An additional dry
360-second case exercises multiple cloud minor steps.

The analytic absolute bounds were fixed before testing:

| Quantity | Bound |
| --- | ---: |
| Temperature | `5e-4 K` |
| Mixing ratio | `1e-7` |
| Phase moisture balance | `1e-8` |
| Transported species | `1e-9` |
| Precipitation | `1e-8` |
| Column balance | `1e-7` |

These bounds apply only to the controlled mathematical checks, not the exact
source-array comparison. ASan, UBSan, float-to-integer overflow and leak checks
passed the fixtures; supplemental sanitizer coverage also exercised an
original-input column with its full sedimentation substeps. Standalone CMake
and invalid-CLI checks passed.

These results do **not** establish full-model weather conservation, scientific
physical validity or measured GPU parity. No accelerator execution or speedup
is claimed. The recorded serial native run averaged `14556.876949 ms` per call
and printed rain/snow checksums `2.759990` each; timing is host-dependent and
covers the kernel only. Allocation, initialization, checksum calculation and
optional state capture are outside timing. Native output has no built-in
`PASS`; the separate validator prints `PASS` after its actual checks.

## Build and test

Commands below run from the repository root. The standard and full-reference
commands are substantial jobs; existing completed verification need not be
repeated for documentation-only changes.

```sh
make -C src/wsm5-serial
make -C src/wsm5-serial run  # Original ./main 10 workload

cmake -S src/wsm5-serial -B src/wsm5-serial/cmake-build -DCMAKE_BUILD_TYPE=Release
cmake --build src/wsm5-serial/cmake-build

g++ -std=c++17 -DMKX=4 -O3 -Wall \
  src/wsm5-serial/accuracy.cpp src/wsm5-serial/source_cpu.cpp \
  -o src/wsm5-serial/accuracy
src/wsm5-serial/accuracy  # Controlled fixtures and source comparisons
```

For a new full verification, choose a fresh capture filename. Capture contains
all 15 arrays for every actual repetition and occurs after each timed call.
The validator then performs all ten full-grid source executions independently:

```sh
WSM5_CAPTURE=/tmp/wsm5-state.bin make -C src/wsm5-serial run
src/wsm5-serial/accuracy /tmp/wsm5-state.bin
```

Public fixture sanitizer commands:

```sh
g++ -std=c++17 -DMKX=4 -O1 -g -fno-omit-frame-pointer \
  -fsanitize=address,undefined,float-cast-overflow \
  src/wsm5-serial/accuracy.cpp src/wsm5-serial/source_cpu.cpp \
  -o src/wsm5-serial/accuracy-san
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  src/wsm5-serial/accuracy-san
```

The CLI accepts exactly one positive integer repeat count no larger than
`INT_MAX`. Local `constants.h`, `spt.h` and `utils.h` are required; production
and validation builds need only a host C++ compiler.
