# Gamma correction serial

```
make
make run
# Original work: ./main 7680 4320 256 100
make accuracy test
```

The source generates33,177,600 deterministic grayscale BGRA pixels from its
double-precision complex quadratic fractal: c near(-0.7436,0.1319), magnification
2,000,000, escape squared norm<=4, maximum1000 steps, accumulation
`exp(-sqrt(nx*nx+ny*ny))`. It clamps the resulting double to[0,255] before
uint8 truncation. There is no RNG or warmup. Every100 physical gamma calls gets
a fresh full original-image copy, not the preceding output. Source OMP covers
all pixels, including tails. The default also exactly covers129600 CUDA-style
blocks of256, so the original CUDA no-tail-guard limitation is not exercised.

Production retains FP32 luminance `(0.3f*r+0.59f*g+0.11f*b)/255.f`, left-ordered
`255.f*v*v`, uint8 truncation and the original ineffective post-cast `>255`
guard. ALL channels, including alpha, are set to the resulting gray. Pixel
byte layout is the original B,G,R,A. The native reference uses the separate
original source lambda; native equality is exact, with no numerical tolerance.
Original stdout PASS/FAIL and return0 convention are retained. Nonpositive and
overflowing image/repetition/block domains are rejected rather than invoking
source-undefined allocation/division behavior. Block size is the original OMP
thread-limit parameter, not a CPU worker/thread count. No threads/offload/SIMD
intrinsics, cached gamma results, different input or reduced repetitions.

## Full-field verification

```
cmake -S . -B /tmp/gamma-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/gamma-build -j2
ctest --test-dir /tmp/gamma-build --output-on-failure
# NEW capture path, bounded example:
GAMMA_CAPTURE=/tmp/gamma-tiny.bin ./main 33 17 256 3
./accuracy --validate /tmp/gamma-tiny.bin
# Full run (do not duplicate an already-live/frozen standard):
GAMMA_CAPTURE=/tmp/gamma-full.bin ./main 7680 4320 256 100
./accuracy --validate /tmp/gamma-full.bin
```

Capture is exclusive-create and records every actual raw fractal double,
original BGRA pixel, native-reference pixel and first actual output pixel.
Every later actual full input/output is compared byte-for-byte to the ACTUAL
canonical fields before lossless repeat-reference encoding; every physical
call has a complete field-count/comparison ledger. No expected output is used
as captured actual data. This retains all values without13GB repeated frames.
The production still copies and computes all100 frames; deduplication is an
observer outside the timer, never a production computation shortcut.

Every raw double/input is checked against the byte-exact original ImgFractal
helper and original clamp/cast order. Every output field is checked against a
separate source CPU lambda and independently against integer `c*c/255`.
For grayscale, ideal luminance is exactly c. Interior square/255 values are
at least1/255 from integer boundaries, comfortably outside a FP32 gamma20
forward-error bound; endpoints0/255 are checked explicitly. Thus exact byte
agreement with rational gamma is expected for the actual grayscale domain.

Fixtures exhaust all256 grays and16,777,216 RGB combinations, BGR/alpha and
tail coverage, plus analytic zero/period-two/escape fractal orbits and source
coordinate/domain tests. The original FP32 color formula has77 RGB inputs
whose output differs from ideal decimal-coefficient quantization by one byte.
Color fixtures report these differences and verify derived FP32 error intervals;
they do not claim all-color ideal-byte equality or change native tolerances.
Full actual grayscale fields are checked exactly, not with those intervals.

`ImgPixel.hpp` and `source_fractal.hpp` retain original Intel MIT helper bytes.
`LICENSE.MIT` supplies the MIT notice declared by those source headers;
`LICENSE` preserves the repository BSD license. The existing scalar image
storage avoids the unused original BMP metadata's uninitialized size fields.
No BMP-header/I-O validation or debug-BMP equivalence is claimed.

Fractal source-bit equality is not a claim of globally stable arbitrary-precision
Mandelbrot boundary iteration: finite-precision chaotic orbits can diverge.
Independent analytic orbit fixtures test controlled cases, while the full raw
fractal is checked at original FP64 precision/order. No measured GPU execution,
GPU parity or speedup claim is made. Input generation, transfers, observation
and verification are outside kernel timing; real kernel timing retains the
source FP32 time accumulator and includes call overhead. Capture comparison
can affect cache behavior even though its time is excluded.
