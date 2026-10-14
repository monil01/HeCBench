# Serial Rush–Larsen

`make run` retains the original100 time steps and100,000 nodes, all19 FP64
states, source initial values/parameters, dt0.02E-3 and every complete update.
The original no-argument1,000,000-step/one-node contract also remains available.
Host Make/CMake only; no OpenMP, threading, offload or authored SIMD.

The CPU reference and parameter initialization are byte-identical to the
original OMP helpers. The timed scalar kernel body retains every source
equation; no uniform-state caching, node skipping, changed precision or adaptive
step shortcuts. Setup and CPU reference remain outside the timed region.

Original output is RMSE, without a numerical tolerance. This serial reference
additionally rejects nonfinite state fields and applies the documented runbook
default abs(actual-expected)<=1e-3*max(1,abs(expected)) to every field. Valid
standard output remains RMSE0. Malformed CLI/allocation failure now rejects safely.

`make check` tests heterogeneous nodes, zero-dt identity, exact original CPU
state updates and independently derived closed-form Xr1 gate values. A private
long-double source-equation trajectory additionally checks all full-standard
final fields without changing production FP64. These checks certify source
equations, not physiological model accuracy or executed GPU parity.
