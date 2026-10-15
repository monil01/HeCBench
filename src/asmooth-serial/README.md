# ASmooth: sequential source reference

Plain single-threaded C++ translation of the three computational stages in
`../asmooth-omp/main.cpp`, checked against `../asmooth-cuda/reference.h` and
the CUDA source. No accelerator runtime, authored SIMD, or thread library is
required. See [LICENSE](LICENSE) for the repository BSD 3-Clause notice.

## Workload and initialization

Build with `make`. The original Make workload is:

```sh
./main 8192 2000 9 100
```

Arguments are square image dimension, integer threshold, exclusive radius
limit, and physical repetitions. Radius limit 9 examines radii 1 through 8,
not a fixed 9-by-9 kernel. Repository metadata separately specifies
`./main 10000 1 5 1`; it is a different workload and does not replace Make100.
Both complete contracts were validated. Standalone CMake builds the
`asmooth-serial` executable from the same computational sources.

Input pixels are FP32 representations of `rand() % 256`, initialized once
after `srand(123)`. No input dataset or synthetic replacement is needed.
The C library determines the `rand()` sequence; validation on the tested
glibc host independently reproduced every original-workload draw. Production
continues to use the original C-library RNG, not a replacement generator.
Arithmetic remains source FP32 with int32 indexing/boxes; native tolerance
remains absolute `1e-3f` for norm/output and exact integer box equality.
Nonfinite results fail. Complete source-array bit comparisons add a stricter
check without widening that tolerance.

## Actual operator: adaptive column-normalized redistribution

This is **not a generic blur** and is **not constant-preserving near borders**.
All three phases execute on every physical repetition, in source x/y and
neighborhood i/j order:

1. For each center, examine increasing radii while the original-image box sum
   is below threshold and radius is below the exclusive limit. Select the
   first examined radius reaching threshold, or the last examined radius.
   A box is usable only if its **entire** square fits the image: borders are
   not clipped, padded, wrapped, or reflected. Store the radius even when the
   selected box is invalid. Scatter `1.f / area` from each valid selected box
   to every pixel in that box, accumulating the norm field sequentially.
2. Divide each working-image pixel by its norm if the norm is nonzero;
   otherwise leave that pixel unchanged.
3. At each valid selected center, gather the FP32 mean of its normalized
   working-image box. For an invalid box, do not write the output location.

If `A[c,p]` is `1/area(c)` for pixels in a valid selected box and zero
otherwise, the active-search ideal operator is `A * D^-1 * input`, where
`D[p,p]` is the column sum of `A`. It is not ordinary row-normalized
convolution. In exact arithmetic total output equals input mass at **covered**
pixels; uncovered input is not redistributed. This identity does not imply
constant preservation at edges or exact conservation in FP32.

The source initializes the output once. Each repetition restores the working
image from immutable input and clears norm **before** timing; box choices are
overwritten, but output is not cleared again. Invalid-box output therefore
retains its initialized zero. All physical repetitions recompute all three
stages; no cached answer or omitted iteration is used. Setup, restoration,
reference checks, and optional state I/O are outside production timing.

Source-defined corner modes are retained: threshold <= 0 or radius limit <= 1
skips the search/scatter, leaves radius 1, and still performs valid radius-1
gathers of the unchanged image. The active-search mass identity does not
apply to this mode. Invalid parsing, dimension/index overflow, nonpositive
repetitions, and radius limits above 10 are rejected. The last guard avoids
overflow of the original fixed ten-entry radius histogram.

## Canonical reference state and portability notice (P1)

The original driver allocates CPU-reference `h_norm` and `h_out` with
uninitialized `malloc`, then accumulates into norm and retains unwritten
output elements. Those indeterminate values do not define a meaningful
numerical oracle. This serial port retains its existing **zero-initialized
intended canonical reference state**, with a fresh original-image copy.
This is an explicit P1 defined-state interpretation, not a claim to reproduce
undefined contents of an original driver allocation. The reference helper
is separate from production; it is not used as the production implementation.

Sequential scatter replaces accelerator atomics with deterministic source
lexicographic contribution order. GPU atomic scheduling, accelerator fastmath,
and reciprocal division may produce different FP32 rounding. No coefficients,
precision, thresholds, or native tolerance were changed to conceal that limit.
GPU execution was unavailable: CUDA validation was a complete **read-only
source audit**, not a runtime GPU match.

## Completed validation evidence

The original `8192 2000 9 100` workload completed independently under Make,
CMake, and address/undefined sanitizers, each with native PASS and actual
exit 0. Full SAN100 completed in 2337.670678 seconds. The separate full
metadata workload also exited 0. Evidence covers actual arrays, not labels
or production roundtrips alone:

- Mechanically extracted original OMP stages executed independently at all
  300 phases across all 100 repetitions: 134,217,728,000 compared bytes exact.
- All four complete normalized-image/norm/output/box arrays matched the
  original CPU reference on fresh input and zero accumulators: 268,435,456
  values bit-exact. Immutable input plus these four actual fields form one
  1,342,177,344-byte capture; CMake, SAN, and source-stage runs compared every
  byte. Capture reads never supply production inputs.
- A genuinely independent mathematical checker validated all 67,108,864
  original input pixels/RNG draws, integer summed-area radius selection,
  transpose/pull incidence normalization, FP32 rounding-order shadows, and
  long-double rational operator/rounding and covered-mass identities:
  536,870,933 checks passed. No production helper generated this math oracle.
- Constant, impulse, zero, polynomial, boundary, and skipped-search fixtures
  covered sizes 1 through 17, several radius/threshold modes, and repeated
  execution: 3,780 cases / 2,523,966 checks, also under sanitizers. A known
  interior radius-1 average of `x*x+y*y` adds `4/3`. Another 49 CLI, state-I/O,
  allocation-failure, native mismatch, and NaN tests had expected real exits.

For the original input, the ideal total mass was 8,556,970,830; actual FP32
output summed to 8,556,970,168.33019. Maximum deviation from rational ideal
norm was `2.94471274e-7` and from ideal output `7.60904948e-5`. Independent
FP32 shadows were bit-exact. These are measured source-rounding limits, not
an exact physical-conservation claim or a tolerance/precision adjustment.
Instrumented source-audit timing includes validation and is not production
performance evidence.

Optional `ASMOOTH_STATE_FILE` is a post-check observer: an absent file is
created exclusively; an existing file is compared in full, read-only, with
exact header, all five fields, and EOF validation. Mismatch/I/O failure exits
nonzero. No state file is required for ordinary execution.

Detailed receipts and independent validation code are coordinator-private
under `.porting-state/porting_logs/asmooth-serial/`; they are not part of the
source package. Documentation/license additions do not alter the numerical
source freeze or invalidate the completed computations.
