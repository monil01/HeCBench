# Quartic minimum serial reference

`make run` preserves the source `./main 100`, N=1999999 and all three
reference, unsplit and four-partition-plus-remainder phases. Each invocation
allocates source work arrays and computes both QR/discriminant and root/selection
stages. Every repeat really executes; steady-clock timings include workspaces
as the original wrappers do, excluding initialization and comparison.
`make smoke` is explicitly separate, N=1003 and one repetition.
`make check` uses the independent original CPU implementation, analytical roots
and a double bisection solver, with the source absolute1e-3 finite tolerance.

The original CPU reference is copied with only OpenMP pragmas removed. Its
mixed-double literals remain distinct from the direct float32 GPU equations.
Initialization reseeds MT19937_64 to1993764 independently for every coefficient
array, so all five start identical; only A's zero values change to1. E is unused
by the source solver. The source selection compares an antiderivative expression,
not a repaired quartic objective; literal equations and branch threshold remain.

Source degeneracy: A=1,B=C=D=0 enters acos(0/0) and outputs NaN. This port
preserves and explicitly counts matching NaN classifications instead of
silently relying on fabs(NaN)>tolerance being false. Finite values must pass
the unchanged absolute tolerance; mismatched exceptional values fail. Matching
NaNs are evidence of source behavior, not valid mathematical minima.
Invalid repeat/CLI and failed comparisons return nonzero. Stream scheduling
is sequential; GPU-specific banners are labeled serial. No GPU runtime,
OpenMP, threads, intrinsics, or vendor numerical libraries are required.
GPU execution comparison is unavailable on this host, not claimed as passing.
