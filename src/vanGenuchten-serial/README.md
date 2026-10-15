# vanGenuchten serial reference

`make run` restores the original `256 256 256 1000` workload. `make check` and
standalone CMake/CTest provide bounded tests. This port executes the complete
original OpenMP FP64 kernel, with only its pragma removed, in a separate
translation unit. It no longer uses the CPU checker as production or reduces
the problem to `64³ × 10`. All 16,777,216 points are recomputed on each of
1,000 physical calls, with the original constants, formulas and evaluation
order; no cached result, higher precision, warmup or convergence shortcut.

The original deterministic linear Ksat/pressure inputs, all eight arrays,
CPU check before timing, output labels and absolute `1e-3` threshold remain.
Dimensions/product, allocations, finite results and evidence I/O are guarded;
native FAIL and evidence failures return nonzero. Arrays use ordinary vectors
for exception-safe cleanup, and are value-initialized outside timing.

Host portability: bundled `reference.h` uses unqualified `abs(_psi)` where
`_psi` is double. A plain GCC build otherwise selects C `abs(int)`, truncating
pressure and corrupting its storage derivative. `using std::abs` before the
unchanged original header selects the floating overload. The production body
already uses `fabs` and is unchanged. An explicit negative fixture demonstrates
the legacy derivative corruption: at pressure -0.00731, correct C is about
0.0190473 while the integer-abs reference yields zero. Raw host GCC behavior
without this binding correction is not claimed equivalent. No CUDA compiler
or accelerator execution was used to establish a runtime match.

Independent accuracy checks derive saturation, moisture and conductivity in
long-double log/expm1 algebra, and capacity from the analytic moisture
derivative with its metres-to-centimetres chain factor. They do not call the
production formula or bundled checker. Finite differences independently check
the derivative; saturated/zero/near-zero/dry limits, positivity, moisture and
conductivity bounds, tails and repeat reset are covered. Every actual final
input/production/source-CPU value is checked, not sampled. Original FP64 source
results also match the corrected-overload original reference exactly on the
standard domain; independent errors are checked at unchanged absolute `1e-3`.
Extreme dry-limit cancellation in source conductivity is retained, not fixed
by changing production precision or formulas. This is a benchmark of the
specified constitutive relations, not empirical validation for arbitrary soils.

`VANGENUCHTEN_STATE_FILE=path` optionally writes a new final-state capture or
fully byte-compares all eight newly computed arrays with an existing capture.
It never supplies data to production, overwrites an existing capture or enters
the timed kernel loop. The 64-byte header records dimensions/repeat; a standard
frame is 1,073,741,888 bytes. CMake executes all 1,000 calls independently, then
compares every final array byte without duplicating the frame. Only final
arrays are captured, not every overwritten intermediate repetition. External
kernel calls without LTO preserve all timed work. Sanitizer fixtures and full
artifact checks are separate from the original 1,000-call native workload;
no full 1,000-call sanitized-production claim is made. Private checkpoints
record actual full-run exits; bounded PASS alone is not full coverage.

No authored SIMD, templates, concurrency, accelerator dependencies or generic
solver are introduced. CPU timings do not establish GPU performance parity.
Original source/reference attribution is retained; no new license grant is
asserted.
