quantVLLM serial reference
==========================

Build with `make` (plain g++ C++17). `make run` invokes the unchanged standard
`./main 4096 5137 1000`. The CLI is exactly three positive integers: number of
tokens, hidden size, repeat count. Invalid counts and extents beyond the CUDA
source's signed-int indexing limit are rejected. benchmarks.yaml lists the
benchmark but supplies no test args/regex/timeout; Makefile is the standard
argument contract. There are no input files or unavailable datasets.

All four original operations run for FP16, BF16 and FP32, in source order:
static scale0.1 with zero point0, static scale0.1 with zero point54, dynamic
symmetric absmax/127, and dynamic asymmetric (max-min)/255 with rounded zero
point. Every precision resets srand(123) and generates rand()%1000-300 exactly.
FP16/BF16 round-to-nearest-even conversion is implemented with portable bit
operations; already-rounded values are expanded into host float storage before
timing. This preserves the values seen by each original kernel's float cast,
but host storage is four bytes per value, not two for the lower precisions.

All quantization math/scales are float32, rounding is nearest-even and INT8
conversion saturates to[-128,127]. INT32 conversion saturation at both limits
is retained; zero-point addition uses int64 to avoid undefined INT32 overflow
before final INT8 clipping. This changes only inputs outside the initialized
benchmark's defined range. FE_TONEAREST is explicitly selected. No fast math
or implicit FMA contraction. Dynamic asymmetric max starts at positive FLT_MIN,
as in CUDA/reference.h (important for entirely negative rows); it is not changed
to negative infinity. Dynamic zero absmax or zero/invalid asymmetric scale is
rejected because source conversions in those cases have undefined NaN behavior.
All standard initialized inputs are finite and avoid these degenerate rows.

The kernels are in quant.cpp, compiled separately without LTO by default, so
every timed repetition is an external computation call. No concurrency, GPU
runtime, BLAS or explicit SIMD. The compiler can auto-vectorize independent
elements. Native host instruction selection is optional (`HOST_FLAGS=` disables
it); CMake uses generic host flags. All repeated calls are measured with
steady_clock and source float-us formatting. Setup, precision conversion and
verification are excluded. No timing is fabricated.

After each timed operation, an independent oracle checks every output byte and
all dynamic scales/zero points exactly. It uses separate max-element/minmax
reductions and double floor/parity for ties-to-even instead of nearbyint and
the port's conversion helpers. Float32 intermediates deliberately match source
precision (double quantization could differ around ties). Source success/timing
labels are preserved. Boolean failure accumulation prevents the source's sum
of signed memcmp results from canceling; failure returns nonzero.

`make smoke` is separately bounded: 3 tokens,33 hidden,2 repetitions. A full
shape invocation `./main 4096 5137 1` is also bounded by repetition count and
does not prove the standard 1000-repeat workload completed. `make check` uses
named literal analytical quantization fixtures, ties/saturation tests, all
finite FP16 encodings, BF16 precision grids for all1000 possible RNG values,
72 independent precision/mode/boundary cases and corruption/undefined-row
rejection. These fixtures are tests only; standard generated input is retained.

`python3 -B cross_verify.py` attempts read-only execution of the existing
src/quantVLLM-cuda/main, never rebuilding/cleaning/modifying its directory.
It uses repository verifier environment/canonicalization and a driver/device
preflight because the CUDA source ignores runtime errors and returns0 even on
FAIL. Focused arguments are3 33 2. Exit2 means unavailable CUDA, not passing
comparison. No coverage database/global ledger is written. Matching canonical
stdout would establish matching self-check behavior, not a dumped-array diff.

Modified translation of quantVLLM-cuda; the original Apache-2.0 license is
included in LICENSE. See the per-port checkpoint for exact commands/results.
