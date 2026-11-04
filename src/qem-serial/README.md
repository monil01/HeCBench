# Quartic minimum serial reference

`make run` preserves the source `./main 100`, N=1999999 and all three
reference, unsplit and four-partition-plus-remainder phases. Each invocation
allocates source work arrays and computes both QR/discriminant and root/selection
stages. Every repeat really executes; steady-clock timings include workspaces
as the original wrappers do, excluding initialization and comparison.
`make smoke` is explicitly separate, N=1003 and one repetition.
`make check` uses the independent original CPU implementation, analytical roots
and a double bisection solver, with the source absolute1e-3 finite tolerance.

The original CPU reference is copied with OpenMP pragmas removed and the
equal-root correction described below. Its
mixed-double literals remain distinct from the direct float32 GPU equations.
Initialization reseeds MT19937_64 to1993764 independently for every coefficient
array, so all five start identical; only A's zero values change to1. E is unused
by the source solver because its constant value cannot change the minimizer.
For A>0, the three-root path now compares the declared quartic objective at
the outer stationary candidates, correcting inherited divisions by4,3,2.
Root construction, ordering, the higher-root `<=` tie, FP32 types and the
original branch threshold remain unchanged. Unsplit, partition and owned CPU
reference paths use the same corrected positive-A comparison.

The original quartic path enters acos(0/0) when rounded Q=R=0. Both serial
solvers now return the repeated cubic root -b/3 directly, following the
original standalone cubic solver's equal-root branch. The x^4 case therefore
returns its mathematical minimum at zero. Every nonfinite comparison fails;
finite values retain the unchanged absolute1e-3 tolerance. Prior NaN evidence
is preserved separately. This partial repair does not establish general
quartic minimization: authentic negative leading coefficients have no global
minimum. Their literal previous computation and finite outputs are retained
pending an explicit domain/output contract; no local-minimum, sign-flip,
bounded-domain or sentinel policy is invented. The independent positive-A
mathematical check retains the stricter binary64 .001 bound, separately from
the native 1e-3f comparison. No whole-benchmark accuracy pass is claimed.
Invalid repeat/CLI and failed comparisons return nonzero. Stream scheduling
is sequential; GPU-specific banners are labeled serial. No GPU runtime,
OpenMP, threads, intrinsics, or vendor numerical libraries are required.
GPU execution comparison is unavailable on this host, not claimed as passing.
