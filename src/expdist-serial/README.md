# Serial exponential distance

`make run` preserves the original 16384-point, 1000-repeat FP32 and FP64
workloads. Each iteration computes every pair's exponential of squared 2-D
distance divided by summed scales. It retains the source 128x32 tile,
256 logical lanes, sixteen pairs per lane, lane-local accumulation, per-tile
sum and final cross-term reduction. Inputs remain A=(1,1), B=(0,0), scales=1;
the analytical result is validation only, never substituted for computation.
The complete original O(N²) host calculation still runs after each precision.
Kernels are in a separate translation unit; no default LTO or repeat caching.

The source's atomic lane sum and OpenMP final reduction are scalarized in
ascending order. This is a valid deterministic arithmetic schedule, not a
claim of unique GPU atomic order or executed GPU equivalence. The original
`math.h` overloads are preserved: expf for float, exp for double.

Explicit source repairs: restore every logical lane/team and shared load
publication; use ceil-sized grids and guard unused partial-tile loads. The
original integer-division-inside-ceil truncated non-divisible sizes, including
the metadata 10000-point case. Valid original 16384-point operation counts and
math are unchanged. Reject malformed/unsafe dimensions and allocation failures;
use a defined floating analytical product instead of overflowing signed int.
Output remains the source timing/device/host/analytical lines, with no invented
PASS marker or native threshold.

Validation-only programs:

```
g++ -std=c++17 -O2 accuracy.cpp kernel.cpp -o accuracy
./accuracy
g++ -std=c++17 -O2 check_state.cpp -o check_state
EXPDIST_DUMP=actual ./main 129 2
./check_state actual.4.bin actual.8.bin
```

Accuracy uses literal source arithmetic and independent long-double pair
geometry/exponentials, including rectangular shapes, tails and nonuniform scales.
The optional actual-state dump is outside timing and never read by production.
Its checker validates every actual input, tile partial and final result using
source rounding and independent analytical mathematics for the native inputs.
There is no source tolerance: mathematical comparisons use the runbook fallback
1e-3 relative-to-max(1,expected); source comparisons are exact. Full-size FP32
sequential reduction has relative analytical error about 0.000421395; it is not
made more precise by changing the source accumulator. CMake and unsuppressed
sanitizers additionally validate a full-size single evaluation and bounded
repeated cases, not the native 1000-repeat standard.

The original Apache-2.0 license is retained in LICENSE.
