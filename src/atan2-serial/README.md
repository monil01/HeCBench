# ATAN2 serial host reference

Original `make run` is unchanged: **`./main 10000000 100`**. It executes100
physical calls each to f32/i32/i16 families (three billion coordinate visits).
Float and int32 sum seven inherited degrees3,5,7,9,11,13,15; int16 sums four
degrees3,5,7,9. Integer13/15 intentionally share source coefficients. Every
coefficient, polynomial/cast grouping and FP32 arithmetic remains verbatim.
No production std::atan2, new template, SIMD/thread/offload, higher precision,
memoization or repeated-work cut. Separate driver/kernel TUs and no LTO ensure
all100 actual calls even though inputs are identical between calls.

Eight allocations and positive CLI are checked. Original srand123/rand input
is retained: interleaved x,y = rand/(float)RAND_MAX +1.57f,20million draws.
Source driver calls compute(n,y,x), so the actual truth angle is atan2(x,y),
not atan2(y,x). Source reference routines and printed native accuracy predicates
are unchanged: float1e-3 absolute and integer/short exact equality; RMSE output
has no PASS string. Final exit additionally rejects mismatch/nonfinite output.

## Necessary source portability qualifications

Seven int32 approximate angles overflow their signed int sum even on the
positive native range. **`-fwrapv` explicitly defines source hardware-style
32-bit two's-complement modulo addition**, including source-control/SAN builds.
This is not a precision change or alternative algorithm. Original int16
narrowing is the GCC/x86 low16-bit convention and is checked. Do not interpret
wrapped sums as a single unwrapped angle. The original polynomial bits and
individual integer conversions remain unchanged.

Source signedzero logic is y<0, not signbit; negative-zero IEEE atan2 behavior
is not implemented. Safe float origin substitutes x=0.2; unsafe float origin
is NaN, and unsafe integer/short origin/NaN/inf conversion is undefined. Float
extreme input sums may overflow, causing range inaccuracies. These source
limitations are reported, not patched by replacing approximations or using
FP64. Native inputs are positive, finite and away from axes/origin.

Original float RMSE mismatch branch mistakenly reads then-uninitialized int
outputs, not the float delta. Source-equal valid input never enters it. That
printed accuracy definition is not changed or trusted as a proof of angular
accuracy. Independent validation checks every actual field and measures true
angle error separately. Rounded source comment accuracy figures are not
formal bounds: e.g. dense fixtures show int degree11/13 errors about1154/224
units versus comments1000/163. Low-degree approximations are intentionally not
correctly rounded libm atan2. No existing tolerance/accuracy definition changes.

## Verification

Host-only standalone CMake replaces copied MODELomp parent-helper integration.
`make check` checks8192 all-quadrant angles; exact diagonals; axes/signedzero;
tiny/large valid scales, source range/NaN limitations, source int wrapping,
short narrowing, and zero/tail/canary loop sizes0,1,2,255,256,257,513.
Original OMP source is compiled read-only with pragmas ignored, symbol-renamed,
and no OpenMP runtime flags: its exact reference bodies provide the full
source CPU control. This is NOT the independent mathematical oracle.

Independent long-double atan2l evaluates truth for every actual input and each
degree, reporting max float-radian errors and circular fixed-point errors
modulo2^32/2^16 for integer sums. Known angle/quadrant identities independently
check the oracle. These truth measurements are separate from native RMSE and
source fidelity, not a made-up1e-3 truth gate for low-degree approximations.
An independent31-word additive glibc RNG (Park-Miller seeding/warmup310) checks
all20million native raw draws and exact FP32 input bits. No external data.

`ATAN2_STATE_DIR` optionally writes state.bin after all timing:24-byte uint32
header magic0x41543231/version1/n/repeats/4/2, then x,y,hf,hi,hs,rf,ri,rs with
widths4,4,4,4,2,4,4,2. Standard frame280000024bytes. I/O is not timed and errors
return nonzero; no evidence environment means no file I/O.

```
make -C src/atan2-serial main accuracy check
python3 src/atan2-serial/check/gates.py .porting-state/porting_logs/atan2-serial/root-gates
# Source/independent full actual validation without a second native run:
src/atan2-serial/accuracy .porting-state/porting_logs/atan2-serial/standard-state 10000000 100
```

The one-shot managed-foreground runner check/run_standard.py freezes exact
sources/default binaries/reference/control hashes, invokes original Make,
and records actual exits, all-field/math/RNG validation and frozen hashes.
No physical accelerator execution claimed. Apache2 LICENSE retained unchanged.
