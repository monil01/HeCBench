# Serial Jacobi

`make && make run` runs the original fixed2048x2048 FP32 problem with no
arguments, external data or RNG. Both original OMP and CUDA use2048; the old
serial256 shortcut is removed. The source stops when normalized FP32 update
error<=1e-5f or after10000iterations, and succeeds only if it stops BELOW that
cap. There is no fixed smaller repeat count or artificial convergence shortcut.
All interior points, every iteration and the explicit copy stage execute.

## Source arithmetic and stages

The OMP-derived algorithm is retained: initialize both fields with fixed
sinusoidal edges and zero interior; i-edge condition takes priority at corners.
The source `sinf(j * 2 * M_PI / (N-1))` expression first computes a double angle,
then converts to FP32 for sinf. Do not replace it with an FP32 pi constant or
idealized zero endpoint. Boundary values remain fixed in both buffers.

Each sweep visits iouter/jinner and calculates `.25f*(left+right+lower+upper)`
with left-associated FP32 additions, then FP32 `df*df` and a lexical FP32 sum.
The separate jouter/iinner copy scans the original whole domain and updates
only interior points. It does NOT swap pointers or use an in-place smoother.
After copying, `sqrtf(error/(N*N))` normalizes by ALL grid points, not just
interior. Progress prints at source iterations0,1000,... before incrementing.
Strict source cap/PASS/FAIL behavior is preserved; failure returns255.

Production always uses2048. Parameterized functions only make bounded unit
fixtures possible; no native shape/max-iteration override exists. Unexpected
CLI arguments fail1; capture/allocation errors fail2. Fields are freed on
failure. Standalone host CMake replaces the copied MODELomp integration.
Compiler uses -ffp-contract=off, no fast-math/LTO, authored SIMD, templates,
threads, offload, library solver, result caching or precision workaround.

## Complete native evidence and independent verification

`JACOBI_DUMP=/new/owned/path ./main` records complete initial, last-previous,
final-new and final-copied fields, every actual FP32 sum/RMS in the trajectory,
and actual uint64 update/copy counters. It refuses an existing dump path.
Size is about64MiB, not a sampled final grid. Entire intermediate fields are
NOT retained for every iteration (that would require over100GB); all error
records and all terminal field elements are retained. No data or work is skipped.
An observer-only prediction decides when to write the terminal fields before
the source copy; it never feeds or alters the source convergence/control logic.
The source still computes its actual sqrt after the copy. Real observer I/O
durations are removed from the per-iteration chrono interval; no timings are
invented or scaled from smaller problems. Total elapsed wall time, when capture
is enabled, honestly includes optional setup/final capture I/O.

`make check && ./check` validates constants, affine and harmonic quadratics,
discrete Dirichlet eigenmodes/eigenvalues over repeated sweeps, impulse/mass,
convexity/max principle, boundary/corner behavior, small/tile-tail dimensions,
copy/update counts and strict convergence/NaN/Inf/cap semantics. Test-only
long-double row-major weighted sums and eigenmode formulas are independent of
the production stencil, not a second production call used as an oracle.

`./check --artifact capture.bin` checks EVERY captured initial/previous/final
field value, boundary and physical work count, every error normalization and
stop/continue decision, exact last-step FP32 formula/reduction, independent
last-step weighted arithmetic and residual/mass/symmetry bounds. Source has
no field-value comparison tolerance; independent field checks use the runbook
1e-3*max(1,abs(expected)), while literal source checks require exact bits.
The1e-5 native stopping tolerance is never widened or replaced by this bound.

`./check --full-source capture.bin` additionally executes the ACTUAL COMPLETE
original OMP main.cpp read-only as a sequential CPU reference. Allocation,
sqrt and free observers compare the entire initial/last-previous/final fields
and EVERY error/reduction in its independently executed full trajectory.
It is test-only, not linked into production and never used as a production
result source. Its observed timing includes checker work, so is NOT a reported
benchmark performance result. CMake/SAN artifact validators can inspect the same
actual native capture without repeating this expensive source-reference run.

## Source quality and platform limitations

The native error is RMS UPDATE, not the equation residual or distance to the
steady harmonic solution. FP32 summation of millions of positive squares loses
low-order contributions; independently measured true delta RMS and residual
are printed separately without changing production precision/tolerance or
pretending source stopping proves full harmonic-solution accuracy. The
discrete-harmonic sinusoidal steady solution is a diagnostic gap, not an oracle
that the finite-time source is forced to match. Actual sinf endpoint/angle
roundoff also differs from ideal analytic boundary values.

Original OMP parallel reduction ordering is implementation-dependent; serial
uses the written lexical order. CUDA has16x16 shared tiles/halos/barriers,
different neighbor-addition order and shuffle/block/global atomic FP32 sums.
These need not give identical trajectories or convergence counts. Its second
half-warp reduction uses a full shuffle mask while only one row participates,
a source participation-contract limitation. CUDA code is not changed. No GPU
available: read-only CUDA audit only, NOT measured GPU parity. The actual CPU
reference comparison is the original OMP source with pragmas ignored, not an
offload execution. SAN covers bounded production and complete captured-state
validation, not a duplicated sanitizer full-size convergent benchmark.

Private receipts contain exact native/CPU source/artifact exits, source/frozen
hashes and final metrics. Root reviews/stages/commits; generated binaries,
captures and private logs are not source commit files.
