# Serial Mixbench

The original8M-cell128/10 profile, float types, quadratic recurrence,
granularity8/fusion4, stateful warmups and timed repeat counts are preserved.
Only the native validator is repaired: its expected active value is the finite
FP32 recurrence after both warmup and timed calls, rather than the converged
constant0.050807. The original absolute1e-6 tolerance is unchanged.

All cells are checked, including untouched zeros and nonfinite values.
Validation failure returns a nonzero status. No kernel expression, launch
geometry, input initialization, numerical iteration count or source backend
is changed. Original CUDA/OMP sources and previous low-iteration failures
remain retained in verification evidence.
