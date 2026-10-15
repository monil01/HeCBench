# Serial American-option pricing benchmark

`make run` retains the original `./main -runs 100`: 100 timesteps,32768 paths,
100 distinct simulations and327680000 normally distributed samples. The
original default engine/distribution persist across runs without reseeding.
All GBM path generation, first-three-in-the-money scan, four moment reductions,
original QR/3x3 Jacobi-SVD, backward regression/exercise, and final price fold
execute. Existing call and full-W-matrix modes remain supported. FP64,16 Jacobi
sweeps and source thresholds are unchanged; no library solver is used in pricing.

Explicit repairs are required to match the intended CUDA arithmetic: restore
all99 teams/256 lanes and shared scan/reduction phases; restore the fourth
moment omitted in OMP; overwrite beta every timestep instead of accumulating
uninitialized/previous values; use a uniform small-count skip. Five floating
`abs` tests use `std::abs` because plain host `abs(.5)` incorrectly selected an
integer overload. No threshold/precision change masks those bugs. Scalar atomic
reductions have a deterministic ascending order; unique GPU bits are not claimed.

Arguments, dimensions, allocations and finite source states are checked;
owned arrays are freed. Zero-volatility cases are rejected. The original QR
formula is not certified for arbitrary rank-deficient/extremely ill-conditioned
inputs and is not silently replaced with a different solver.

The full100-run actual captures pass655361100 source/input checks exactly and
independent cumulative-log GBM/least-squares validation on every run. Maximum
independent price difference is4.66294e-15. The final source estimator is
0.44747600; the separately printed100-step binomial result is0.44880498.
Monte Carlo/regression and lattice pricing are different approximations:
exact optimal-American pricing or1e-3 agreement with the lattice is NOT claimed.
All100-run mean source estimate is0.447371134539, not a replacement native output.

Native kernel intervals remain the original `do_run` intervals; random generation,
finite checks and optional capture happen after/outside those intervals.
Milliseconds retain the original truncation/FP32 total timing arithmetic.
`AOP_CAPTURE=prefix` writes each actual run to `prefix.RUN.bin`; production never
reads validation data. Stored paths include final cashflows in their last row,
not the original terminal-stock/payoff row; individual intermediate betas are
not persisted. Unused SVD storage has a defined diagnostic initialization.

Validation-only commands (NumPy is needed only for independent validation):

```
g++ -std=c++17 -O2 accuracy.cpp -o accuracy
./accuracy
g++ -std=c++17 -O3 source_control.cpp -o source-control
./source-control prefix 100
python3 check.py prefix 100
```

The source controller mechanically adapts original CUDA 3x3 arithmetic and uses
a separate lane-major schedule and original RNG replay, not production helpers.
The independent validator uses cumulative-log paths and NumPy least squares;
it is never linked into main. Tests include5346 known moment/scan/polynomial/
cashflow/GBM/binomial-enumeration/European-CDF checks, sanitizers, both payoffs,
optional full W, invalid input and a negative test rejecting the old integer-abs
result. Full-shape CMake and sanitizer checks use one run, not the full100.
All original NVIDIA notices are retained. No GPU execution comparison is claimed.
