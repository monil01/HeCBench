# Colorwheel serial

```
make
make run
# Original workload: ./main 10 4096 100
make accuracy test
```

The production `compute_color.hpp` is the literal OMP `setcols/computeColor`
body and attribution. Its55-entry integer color wheel is constructed INSIDE
every pixel call, with transition lengths15,6,4,11,13,6. No authored static
wheel/table cache, alternative HSV coloring, analytic shortcut, SIMD intrinsics,
threads/offload, higher precision, changed tolerance or reduced work. Ordinary
compiler constant folding is allowed. There is no RNG or warmup.

Source FP32 coordinates retain each divide/multiply/subtract/divide stage:
`range=1.04f*truerange`, half-size integer division, then normalized flow.
`sqrtf`, `atan2f(-fy,-fx)/(float)M_PI`, index scale54 (not55), integer wheel
ramps, FP32 interpolation and BGR-byte truncation remain unchanged. At rounded
radius<=1 saturation increases with radius; outside it uses*.75. The output
starts zero once, black coordinate axes stay untouched, and every100 physical
kernel calls recomputes all non-axis pixels. The old per-repeat memset and
reduced1.0/128/1 recipe are gone. GCC noipa/noinline at the render boundary
prevents interprocedural elimination of physical calls, not compiler folding
inside the original pixel body.

## Native check repair

The OMP source compares an allocated but uninitialized `res` buffer rather than
actual `d_pix`. This port intentionally checks EVERY initialized actual output
byte against initialized source gold, as the CUDA path does after its copy.
That is an authorized undefined-verifier repair, not claimed parity with
uninitialized bytes. Absolute per-channel tolerance1 is unchanged. Original
stdout labels and stdout-only failure/return0 convention remain; runners also
check stdout. SourceCPU validation additionally requires exact source bits.

## Validation and full-field evidence

```
cmake -S . -B /tmp/colorwheel-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/colorwheel-build -j2
ctest --test-dir /tmp/colorwheel-build --output-on-failure
# A NEW capture pathname, bounded example:
COLORWHEEL_CAPTURE=/tmp/colorwheel-tiny.bin ./main 10 65 3
./accuracy --validate /tmp/colorwheel-tiny.bin
# Full workload; do not duplicate an already-running/frozen standard:
COLORWHEEL_CAPTURE=/tmp/colorwheel-full.bin ./main 10 4096 100
./accuracy --validate /tmp/colorwheel-full.bin
```

Capture stores raw source-gold BGR and ACTUAL first output. Every later actual
frame is compared over EVERY byte to that actual canonical frame BEFORE
lossless repeat-reference encoding, with a complete100-call byte-count ledger.
This preserves all actual values in~101MB rather than storing5GB of identical
frames. Production still executes every pixel/call; only observation is
deduplicated, never the computation. Capture exclusive-create, observer I/O
and comparisons outside measured intervals. With capture, timing sums actual
call intervals; without capture it is one continuous loop interval. Observer
cache effects and call/clock overhead preclude a GPU-performance comparison.

Full validation checks every actual canonical channel/source gold against
separately compiled literal sourceCPU functions and independent mathematics.
All subsequent actual channel fields are covered by full-byte equality, not
sampling or expected-output fake captures. Independent coordinate stages use
wide arithmetic with explicit FP32 rounding. Wheel endpoints are independently
derived by integer rational floor/ceil ramps, without production construction
loops. A quadrant-based long-double angle parameterization, byte-space linear
interpolation, radius saturation/attenuation and floor quantization check
every non-axis pixel with unchanged1byte tolerance; axes/conservation are exact.

The actual method's branch is defined by the FP32-rounded squared-sum and sqrt.
Independent math reconstructs that rounding before testing<=1; it does NOT
upgrade the production branch to an ideal real circle. A separate ideal-circle
oracle reports branch disagreements/max byte differences. Controlled fixtures
include a64-byte difference caused by crossing this discontinuous branch after
rounding, even though typed-radius math remains within1byte. Do not claim
unrounded ideal-circle equality from typed-radius verification. Signed zeros,
quadrants, radius neighbors, all55 rational knots, known transition colors,
origin/outer attenuation and odd/tail-size black axes are tested explicitly.

`LICENSE` copies the repository BSD license; original Daniel Scharstein
attribution stays in the literal source body. No measured GPU execution/parity
or library-internal claims are made. Nonfinite/zero ranges, size<=1, overflowing
image domains and nonpositive repeats are rejected instead of source-undefined
behavior. Native/source-bit correctness and mathematical approximation/rounded
branch quality limits are distinct and reported separately.
