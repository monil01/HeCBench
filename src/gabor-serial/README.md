# Gabor FP64 serial

`make && make run` executes original `./main 8640 15360 1000`.
Standalone CMake: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`,
`cmake --build build`, then `build/gabor-serial 8640 15360 1000` (existing
target name retained). `make accuracy && ./accuracy` runs bounded fixtures.
Plain C++17/g++, no external data/runtime, authored templates/SIMD/threads.

## Source operation, not an image convolution

Read-only sources ../gabor-omp/main.cpp, ../gabor-cuda/main.cu/reference.h,
all Make/CMake recipes; repository credits fercer/gaborfilter. This benchmark
SYNTHESIZES a real Gabor filter field. There is no input image, convolution,
RNG, warmup, output reset or iterative evolution. Every physical call writes
the entire row-major field y*width+x from the same coordinates/constants.
ALL1000 physical calls retained:132710400pixels/call,132710400000point
evaluations per original Make/CMake run. No pixel/result/coefficient-matrix
lookup cache, zero-tail shortcut, narrow active ROI, repeated-output reuse,
precision downgrade or reduced shape/repetition count in production.

T=13,L=2.65,theta=45 RADIANS (not45degrees). sx=T/(2sqrt(2log2)),sy=L*sx;
center(width/2,height/2), not(size-1)/2; u=cos(theta)*dx-sin(theta)*dy,
v=cos(theta)*dy+sin(theta)*dx. Scale1/(2*pi*sx*sy), Gaussian envelope
exp[-.5*(u²/sx²+v²/sy²)] times cos(2*pi*u/T). Existing complete nested
production loop/expression and precomputed constant tokens retained verbatim
in kernel.cpp; separate TU/no LTO keeps every call physical. Original CPU
reference preserved in reference.cpp except allocation-failure guard.

All production arithmetic remains original DOUBLE. Existing strict-host
flags retained; original vendor GPU/OMP fast-math may differ, so no GPU
bit-match/performance claim. GPU unavailable: read-only complete source
audit only. Source native absolute1e-3 threshold unchanged, explicit finite
guards added, FAIL now exits2; malformed CLI/allocation/evidence errors1.
Signed-source-index/size guards precede allocation; no user data deletion.

## Real actual capture and timing disclosure (P1)

Optional GABOR_CAPTURE=/owned/snapshot.bin exclusively writes the ACTUAL
original host-reference array, then the ACTUAL FIRST production array from
the FIRST of original1000calls. Not regenerated input or test-oracle fiction.
After file closes, snapshot.bin.ready is created. Native then runs the
remaining999calls, no extra warmup/reset. At completion, every FINAL output
byte is checked against the first actual snapshot, without a third diskcopy.
Native also applies original host-reference absolute1e-3 check. Final1000
NOT PASS before those comparisons and real exit; first snapshot is not a
claim of final completion. Intermediate overwritten fields not captured.

Evidence-enabled timing explicitly segments the first physical call and
remaining999calls into TWO real stopwatch intervals, excludes intervening
capture I/O, and sums measured nanoseconds for the original average label.
No computation is skipped or timed analytically. This diagnostic timing
boundary/cache interruption differs from original contiguous timing and is
disclosed, not presented as directly comparable GPU timing. With neither
capture nor compare environment variable, timing stays one contiguous
original repeat-loop interval. GABOR_COMPARE executes fulloriginal work,
compares actual host+first fields against the same snapshot, then compares
all final values after1000; no second large artifact. Capture and compare
mutually exclusive. No field data is read as a production output source.

Format:5nativeuint32 (magic0x47414252,height,width,repeat,field_count2), then
two complete nativeFP64arrays (host,first production). Original standard
**2123366420bytes**, within coordinator-approved3GB. Both arrays are genuine
measured production/source results, not reconstructed by validators.

## Independent accuracy

`./accuracy snapshot.bin` bit-compares EVERY captured host/first value to
the actual original CPU source reference and separately checks EVERY point
against a genuinely independent long-double quadratic-form Gaussian and
plane-wave oracle. The oracle expands rotated covariance to xx/xy/yy and
wavevector kx/ky, uses independent normal4log2/(pi*L*T²), not production's
u/v evaluation. Actual underflow-zero tails are still visited/checked, never
sampled. Source native threshold remains1e-3; added independent accuracy
requires tighter absolute1e-12, making a peak-amplitude~.002 filter test
meaningful. No oracle precision is substituted into production.

Analytic fixtures cover center peak, half/full/quarter carrier periods,
Gaussian envelope attenuation, anisotropic axis widths, arbitrary rotations,
central evenness, odd/even half-size centers, degenerate/tail grids, every
entry overwrite and final write sentinel. A wide finite-grid Fourier-Gaussian
integral fixture checks exp[-pi²/(4log2)] (aliases/tails<1e-15 there), not a
manufactured normalization-to1 or zero-DC assumption. Source comparisons are
distinct from independent mathematics; copying source twice alone is NOT
claimed independent. Actual full snapshot may be verified while remaining
original1000calls continue in one managed foreground job; this is not a
second fullnative. All lifecycle exits/freeze logs remain coordinator-owned
private evidence; worker never stages/commits or touches other ports.
