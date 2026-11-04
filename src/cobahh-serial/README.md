# COBAHH serial

Build with `make`; run `./main <neurons> <repeat>`. `make run` uses the original
CUDA and OpenMP Make profile, 1000000 neurons and 10 update steps.

The supplied CPU update equations, FP32 state arrays, rounded coefficients,
fixed time and timestep, and seed2 random recipe are retained. Initialization
uses the original expression precision: binary32 bases plus binary64 signed
increments, followed by assignment to binary32 state arrays. This corrects the
serial translation's premature rounding of those increments.

All N neurons receive the prescribed seven random draws. The original CUDA
and OpenMP drivers began initialization at index1 even though both update and
RMSE loops consume indices0 through N-1, leaving a real neuron undefined.
Starting at0 therefore changes the original assignment of random draws to
neurons1 through N-1. The serial version already initialized from0; its draw
order is unchanged by the expression-precision repair. A corrected original
CPU comparison must disclose this initialization repair, rather than claim
parity with the undefined original execution or GPU operation order.

The native RMSE compares two calls of the same CPU implementation. Independent
all-value verification and retained earlier diagnostics belong to the separate
verification evidence, not to that duplicate self-check. Verification scope
depends on which full profiles complete within the campaign's time limits.

Fresh verification covered the full 1000000/10 profile and the retained
4096/1, 1/1, 31/2, 32/2, 33/2, 257/3, 4096/2 and 4096/10 profiles. Every
initial value and every update of both state copies was checked. Corrected
original CPU state outputs agree bit for bit; independent affine ODE flow
checks pass the unchanged `1e-3 * max(1, abs(expected))` bound, with largest
scaled error 0.000557114. The full native run took 3.02 seconds on the recorded
verification host. Original initial-neuron and expression-precision findings
and the prior conditional results remain in the frozen verification evidence.
No GPU execution or GPU numerical identity is claimed.
