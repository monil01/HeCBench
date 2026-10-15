# Serial content-adaptive resampling

Modified 2026-10-15 from the OpenMP/CUDA sources; GPLv3, see `LICENSE`.
Build with `make`, then `make run` executes the original `./main 100`.
Default parameters are `{128,3,480,640,9,1024,1024}` with padding/offset unit1:
117,964,800 output cells, nine ordered bilinear taps per cell, all100 physical
calls. There is no warmup. The native contract prints average kernel seconds
and RMSE; it has **no numerical PASS threshold** and this port invents none.

The production kernel is the literal OMP loop body with the target pragma
removed. Float coordinates, floor/fractions, macro-expanded integer clamps,
four interpolation terms and nine-tap accumulation order are retained. Each
physical call enters a separate non-LTO translation unit, GNU `noipa` prevents
call elimination, and there is no result/interpolation-coefficient cache.
No authored SIMD, threads, new templates or accelerator headers are used.
The source CPU `reference.h` is retained, not another call to production.

The image allocation is deliberately `(image_w+1)*(image_h+1)` per batch and
channel, but the authentic macros use `image_w*image_h` stride. All allocated
values, including the unused tail, consume RNG draws. LCG seed123, multiplier
2806196910506780709, add1, modulus2^63 are retained: ALL image bytes converted
to float, THEN ALL kernel bytes to float, THEN interleaved h/v double draws
converted to float. Native source RMSE retains its FP32 accumulator and source
seconds conversion. `utils.h` only adds a guard and inline linkage for the
same RNG body across translation units. The original license is retained
verbatim except an added final newline; reference.h is unchanged.

Border behavior is source-specific: fractional parts come from the unclamped
coordinate; the floored lower index is clamped first and its successor is
then clamped. Negative-coordinate fixtures therefore are not equivalent to
clamping the continuous coordinate to the first pixel. Actual default inputs
use nonnegative offsets; the layout's largest valid index is inside the
1024-stride image prefix, not an assumed1025-stride image.

`make accuracy && ./accuracy --fixtures` checks source-bit equality, independent
long-double bilinear weights, asymmetric/affine/constant/edge cases, support,
partition, inverse coordinates, guard values and double-to-float RNG rounding
boundaries. Constant-image results use a conservative FP32 gamma32 rounding
bound, not a false exact-constant assertion. Validation introduces the runbook
supplemental criterion `abs(actual-real) <= 1e-3*max(1,abs(real))`; this is NOT
a native threshold or a relaxation of any source threshold. Production FP32
precision and order are unchanged. Real-valued coordinates differ from rounded
source coordinates; the validator reports errors and floor crossings rather
than claiming exact real arithmetic or measured GPU parity.

Standalone CMake: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release` and
`cmake --build build`; targets are `car-serial` and `car-accuracy`. The existing
optional `<repeat> B C H W image_w image_h` form supports bounded tests only;
it does not change the default full workload. Invalid/nonpositive arguments,
int-index overflow domains and allocation failures are rejected before work.

Optional whole-field evidence uses `CAR_CAPTURE_DIR`, `CAR_CAPTURE_MODE=create`
or `compare`, and an exclusive `CAR_LEDGER` filename. Create mode writes actual
image/kernel/h/v/output/reference arrays,6,804,211,200 raw bytes at full shape.
Compare mode regenerates production inputs normally and bit-compares every
actual field before recording lossless aliases to the first actual set. Every
actual output of every physical call is whole-field compared; no sampling or
captured data feeds production. `./accuracy --validate DIR LEDGER` audits every
actual RNG value with independent integer128 modular recurrence and explicit
binary64 ties-to-even before FP32 conversion, source output bits, the native
FP32 RMSE, and the independent long-double operator over all output cells.
`--ledger DIR LEDGER` checks all actual completion/alias rows and source bits;
its math claim requires the already validated, unchanged raw-set hashes.
Captures and observers are outside compute clocks; evidence mode sums physical
call intervals. Clock overhead remains, and these are serial CPU timings, not
GPU timings or a GPU hardware/concurrency model.
