# KEOGH scalar numerical reference

Primary source `../keogh-omp/main.cpp`; complete CUDA driver/cache kernel and
`../keogh-cuda/reference.h` also audited. Existing serial numerical function
already matched the source and is moved VERBATIM to a separate TU/noLTO so every
timed call remains physical. Standalone CMake replaces unavailable parent helper.

## Actual original contract

`make run` is restored to **`./main 256 20000000 100`**, as prescribed by ALL
original OMP/CUDA recipes, not the inherited reduced serial `128 4096 10`.
There are **no warmups**. M=256 is the window length; N=20,000,000 is subject
length; C=N-M+1=19,999,745 outputs per call. All100calls execute all windows,
**511,993,472,000 physical window terms** total, no early-exit/cache/repeat cuts.

Source actual stages: srand(123), N subject draws, C average draws, C standard
deviation draws, M upper draws, M lower draws; repeated window calculations;
original scalar source CPU reference; original absolute **1e-2f** native check.
All **60,000,002 raw draws** and original FP32 conversion/division order retained.
There is no external data, query sequence, envelope construction, pruning,
DTW calculation, radius/window argument other than M, or other hidden variant.
OMP inner reduction is scalarized in ascending source i order, matching CUDA's
sequential per-window FP32 accumulation and the original CPU reference.

For each coordinate, source computes z=(subject-average)/std in FP32, then adds
`(z-upper)^2 * (z>upper) + (z-lower)^2 * (z<lower)` with ALL original subexpressions
evaluated, including bool multiplications. Envelopes/statistics are random
provided inputs, NOT actual calculated local statistics/envelopes. Lower may
exceed upper; retain BOTH simultaneous hinge terms instead of an interval-clamp
substitute. No production generic DTW/library/bounds algorithm was introduced.
Source coefficient/precision/timing/tolerance unchanged; no authored SIMD,
templates, concurrency, offload, reciprocal/precision workaround or new modes.
Compiler loop/SLP vectorizers disabled, normal scalar floating instructions allowed.

## Accuracy is not a circular production-twice check

Driver calls the literal original `reference.h` read-only, not its old duplicate
local helper. Full captures retain every CPU reference and production output;
independent validation requires bitwise equality in addition to original 1e-2f.
CUDA's entire 256-lane cooperative cache publication and tail behavior are
source-CPU fixture-compared too; CUDA hardware execution/FMA parity is not claimed.

The independent oracle clears the common denominator algebraically, computes
each positive residual NUMERATOR quadratic in wide test-only arithmetic, sums,
then divides once. It does not call either source FP32 function. Every actual
output is checked against an explicit FP32 forward-rounding theorem, with real
absolute/relative errors and bound utilization reported. This does NOT alter or
relax native tolerance: native source comparison stays1e-2f and is bit-exact here.
Large outputs can have real-math absolute error>0.01 while being source-faithful;
the report counts those separately. Test-only wide math is not production
precision modification. Certified theorem uses source's finite normal domain.

Known exact/boundary/inverted-bound fixtures, interval projections and exhaustive
tiny band-constrained DTW paths prove the bound property WHEN valid ordered
query envelopes exist. Default random/inverted envelopes do not supply that
precondition; no claim default result is a guaranteed DTW lower bound for an
absent query. Default is this source numerical benchmark only.

Source IEEE exceptional behavior is intentionally preserved: zero std, infinity
or NaN can produce NaN via inf*0, and original fabs(NaN)>tol is blind to that.
Fixtures compare classifications; no epsilon/clamp/false-finite repair. Full
validation independently rejects nonfinite actual default outputs and checks
all generated scales positive, preventing a NaN-blind physical PASS claim.

## Build, fixtures and sole full run

```
make
make check
cmake -S . -B build && cmake --build build
python3 check/run_standard.py
```

`make check` NEVER runs256/20000000/100. It runs fullsource fixtures/independent
math/RNG bit construction/exception classification, Make/CMake byte equivalence,
ASAN+UBSAN, valid/tail/degenerate shapes, strict CLI, allocations1..7, checked
capture IO, corruption rejection and nativeFAIL nonzero. Reduced fixture shapes
are explicitly labeled, not cited as standard. Full original RNG preflight is
prediction only, never supplied to production as cached input.

Optional `KEOGH_CAPTURE=/existing/empty/dir` writes whole shape, subject, averages,
stds, M lower/upper arrays, results and original source CPU results. All IO is
outside timing, exclusive-create and checked. Full logical total is
**399,997,980 bytes** (<0.4GB), no subsampling/deletion/duplicate huge artifacts.
OMP's uninitialized unused N-M envelope tails are not data read by either kernel;
CUDA copies only M bound values. Serial retains exactly that initialized M data.

The managed foreground one-shot runner freezes all source/binaries/reference,
records real original make run/time/exit, then performs whole actual source,
RNG and independent math validation automatically. Never delete standard.started
or launch a second full native. Durable evidence lives in matching private logs.
After actual completion, focused NON-launching review:

```
python3 check/run_standard.py --verify
```

Malformed/nonpositive CLI and allocation/IO failures return nonzero. Parent,
nonserial and shared source files remain unmodified. benchmarks.yaml has no
KEOGH test metadata; manual/mechanical complete source audit + literal source CPU
and independent actual math comparisons are the cross-model verification path.
