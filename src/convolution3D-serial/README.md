# convolution3D serial

The source name denotes a channel-reduced, valid NCHW spatial cross-correlation:
there is no filter flip, spatial depth axis, padding or stride other than one.
This port retains the OpenMP kernel's literal `n,m,h,w` loops and FP32
`c,p,q` multiply/add order. CUDA's three grid organizations and optional cuDNN
path were inspected as references; they are not additional OMP kernel families
and no GPU/library execution or measured GPU parity is claimed.

All three original Make recipes are retained:

```text
32 1 6 32 32 5 100
32 6 16 14 14 5 100
32 96 256 26 26 5 100
```

Each recipe runs a separately allocated/initialized 1,000-call warmup, frees its
arrays, then runs a separately initialized 100-call timed phase. All 3,300
physical kernel calls execute; no dot, output, loop or repetition is replaced
by cached data or a closed form. Each phase calls `srand(123)`, fills **weights
first** using `rand()%31`, then inputs using `rand()%13`, initializes output and
reference to -1, and computes the original source CPU reference independently.
The original reference template is retained verbatim in `reference.h`; no new
template framework is introduced. The old serial one-call warmup/one-recipe
cuts and production-function-as-reference have been repaired.

Original whole-output native verification uses absolute error `1e-3f`, unchanged.
For these standard integer-valued inputs, products are nonnegative integers at
most 360 and every partial sum is bounded by `360*C*K*K`: 9,000, 54,000, and
864,000 respectively. Each is below FP32's exact-integer limit 16,777,216;
therefore every product and every ordered FP32 partial sum is exact. This proof
is for this input domain, not arbitrary floating-point convolution. Production
still performs the original FP32 operations; integer math is only the verifier.

```sh
make all accuracy
./accuracy --fixtures
./accuracy --preflight              # exactness/whole-capture forecast, no kernel run
make run                           # original full work; third recipe can be very slow
cmake -S . -B /tmp/convolution3D-build
cmake --build /tmp/convolution3D-build
/tmp/convolution3D-build/convolution3D-accuracy --fixtures
g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer \
  accuracy.cpp -o /tmp/convolution3D-sanitize
/tmp/convolution3D-sanitize --fixtures
```

Optional `CONV3D_CAPTURE=/absolute/new/file ./main <arguments>` exclusively
creates actual evidence. Each phase retains all actual FP32 input/weight values,
every original raw `rand()` draw, its first actual whole output, the separately
computed original reference, and a complete-call ledger. Every later actual
output is bit-compared **in full** with the actual first output before lossless
repeat encoding. Canonical output data is observer-only and never supplies a
production computation. Warmup and timed phases are captured separately; no
assumption of shared initialization/reference substitutes for their real work.

The exact three full capture sizes are 2,970,640 / 1,495,216 / 106,531,504 bytes,
total 110,997,360 bytes, including all 3,300 records and full raw RNG data.
No sampling or second copy is necessary. Source plus all private build/log/test
artifacts must stay within the agreed 200 MB budget; disk/reservation preflight
is required before allocating the full captures.

```sh
./accuracy --validate /absolute/path/to/actual-case.bin
```

Full validation checks both phases' real call ledgers, all original source CPU
reference/output bits, all actual input/RNG fields, and every retained output
with an independently indexed, reversed-order signed 64-bit integer dot. Whole
actual equality checks transfer this source/math validation to every physical
output field without storing duplicate arrays. The integer-domain bound is
checked before claiming exact FP32 equality. Asymmetric signed integer fixtures,
explicit non-flipped known answers, zero/identity/impulse/border/channel/feature
cases, immutable inputs and sentinel guards distinguish indexing and orientation
errors. Sanitizers cover bounded real kernel/reference fixtures and the complete
capture/validator path, not the entire original large standard.

The independent raw-RNG model is checked against the host's glibc `rand()`
context (seed123, lag31/3 additive recurrence); this does not redefine production
RNG or promise identical data on other C libraries. Captures use native-endian
binary32/uint32/uint64. GCC13/glibc2.39, non-fast-math and round-nearest context
are the validated host context, not measured accelerator arithmetic.

Capture, whole-field comparisons, I/O, initialization and verification are
outside each physical-call clock interval. The source FP32-converted timing
expression is restored; the existing `conv3d_s3` label remains for YAML regex
compatibility. Split CPU intervals and observer cache effects are not GPU
timings. Preexisting serial failure-exit propagation is retained; invalid or
nonpositive CLI dimensions/repetitions and signed-int indexing overflow are
rejected before work. No source precision or native tolerance is relaxed.

Modified 2026-10-15 from the repository OMP/CUDA references. The repository BSD
3-Clause terms are reproduced in `LICENSE`.
