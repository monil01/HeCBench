# Romberg serial reference

Build with `make`; `make run` restores the original `128 64 1000` workload.
`make check` runs bounded accuracy fixtures; standalone CMake/CTest are supported.

The production algorithm is the original CUDA fixed-grid quadrature, not the
adaptive `reference.h` previously substituted by this port. Each of 128 logical
teams computes 17 dyadic rows from 65,535 interior function evaluations and two
endpoints. All 1,000 physical calls and the original per-call ascending host sum
are retained: 8,388,736,000 timed `exp(x)*sin(x)` evaluations. Kernel and driver
are separate translation units; no LTO, cached integrals, parallelism, authored
SIMD, new templates, higher precision, or reduced iteration counts are used.

Original FP64 grouping, lane-stride accumulation, row publication and unusual
extrapolation denominator `2^(2*col+1)-1` are preserved. This is **not** textbook
Romberg's `4^(col+1)-1`. A signed-shift/overflow at the last original denominator
is made defined with an int64 shift, yielding 2147483647. All 17 column owners
publish before lane zero consumes them. This canonical serial order does not
claim execution parity with the original missing-barrier GPU kernel or OMP
shared-bound mutations. Legal source shared-array geometry is 17–64 lanes;
unsafe sizes are rejected, not silently clamped to 64.

The native check remains the original whole-integral absolute EPS `1e-7` against
the unchanged bundled CPU reference, with `PASS`/`FAIL` preserved and FAIL now
returning nonzero. Fixed one-group integration over the entire wide interval
does not converge inside EPS and correctly emits FAIL. Reverse 15-to-0 is an
explicit negative accuracy fixture (source error about 0.00156127), not hidden
by a tolerance change. The standard 128-group whole-integral result satisfies
the independent long-double antiderivative inside the same `1e-7` criterion.
Individual intermediate segments are not each guaranteed continuous-integral
absolute EPS: two have errors up to about 1.3873e-7. The checker reports this gap
separately. Every actual segment instead also checks the intended fixed-grid
operator at absolute 1e-7, using closed-form complex-exponential trapezoids and
an independently constructed extrapolation coefficient polynomial. That oracle
does not traverse source sample points or reproduce lane/row accumulation.

`ROMBERG_STATE_FILE=new-path` optionally captures every actual group result and
host sum after every physical call (40-byte header, followed by FP64 records).
It refuses existing paths and propagates write/close failures. Observation I/O
is excluded using measured elapsed intervals; small observer/branch timing
overhead remains. CPU timings are not GPU performance measurements. Every
captured value is checked against a test-only literal source control, plus the
independent fixed-grid and whole-integral mathematics. Source control evaluates
each immutable group once, not a claim of 1,000 source CPU benchmark replays.
All full raw repeated outputs are retained, not sampled or hash-only checked.
`accuracy --state file` verifies a capture; `accuracy --fixtures` covers all
48 legal lane counts, nonpower-of-two groups, repeat reset, canaries, known
intervals, and all 65,535 interior point ownership/dyadic identities.

Private checkpoints record real full-run exits; a passing bounded fixture alone
is not evidence that the full standard completed. No accelerator execution or
cross-libm bit identity is claimed. Original source/reference attribution is
retained in the repository; no new license grant is asserted.
