# Whole-field accuracy evidence and source limits

Original contract: 1080x1920 FP32 grid, cap100, norm `>=4` checked before each
update; one warmup plus1000 physical production evaluations and one full
source CPU reference. No RNG, approximate image, substituted grid, cached
answer, reduced repeat count or higher-precision production computation.

Completed original Make1000 and CMake1000 runs exited0 in238.310314s and
237.749050s respectively. Both complete count fields (4,147,200 values) were
bit-exact, and CMake compared every byte of the original16,600,864-byte capture.
The Make workload is also the exact metadata1000 workload; measured wall time
was below metadata300s. No timeout killed or truncated work.

Separate source auditing mechanically extracted original OMP Point/Scale
methods, then recomputed an independent full source image after EVERY actual
production call. All1001 images, 2,075,673,600 counts / 8,302,694,400 bytes
matched exactly. This477.165675s instrumented run includes validation time and
is not production performance evidence. No per-call image files were stored.

Independent whole-grid mathematics completed8,299,323 checks:

- All2,073,600 counts matched an explicit per-operation FP32 interpreter.
  Every real/imaginary coordinate also matched independently rounded source
  reciprocal/multiply/add mapping. The oracle did not call production Point.
- Independent `complex<long double>` recurrence (64 significand bits on this
  host), using the actual rounded FP32 coordinates, disagreed with FP32 at
  **1,600 pixels / 2,073,600 = 0.0771605%**. Maximum count difference was54.
- Outward-rounded long-double intervals certified2,073,306 capped escape
  counts, all agreeing with the complex recurrence, and left294 unresolved.
  Of the FP32 differences,1,395 were interval-certified sensitivities;205
  occurred among unresolved points. No unresolved point was silently called
  certified. A complete joint FP32/high-precision count histogram covers all
  pixels, not a sample.

These are source FP32 chaotic-boundary sensitivities, not a reason to change
production precision, cap, grid, escape criterion or tolerance. The original
native **count-mismatch fraction >0.05** rejection rule is unchanged and is
NOT used to hide differences from higher-precision mathematics. Host-source
images and independent FP32 shadows are exact; higher precision is reported
separately, not substituted as production or forced to match by a tolerance.

Counts are finite-cap results under the source convention, not an infinite-
time Mandelbrot membership proof. For example, source `>=4` returns1 at c=-2
even though its exact real orbit is bounded; a strict `>4` algorithm would
have different behavior. Nominal conjugate grid positions can round to
nonconjugate FP32 coordinates. Known-point/conjugation/rectangular/boundary/
native5%-threshold fixtures passed22,436 checks, also under ASAN+UBSAN;
30CLI/I/O/allocation/native-failure cases had the expected actual exits.

GPU execution was unavailable: CUDA received a complete read-only source audit
only. Accelerator FMA/fastmath and scheduling may shift sensitive counts; no
GPU runtime bitwise match is claimed. All numerical and interval observations
apply to the tested host, actual source FP32 inputs and the100-step convention.

Full ASAN+UBSAN1000 subsequently exited0 in465.610230s, with native Success,
all1001 production calls, exact source fields and full capture byte equality,
and no sanitizer reports. Automatic default-final-check and managed-queue
closures also exited0. This sanitizer timing is diagnostic, not a claim to
meet the300s ordinary metadata limit; Make/CMake did meet that measured limit.
No ordinary native run requires the capture. Existing capture reads validate
outputs only and never feed production inputs. Storage is initialized once
by vector construction; each evaluation overwrites every count without
per-repeat reset or reuse of prior image values.
