BiCGStab serial reference
========================

Build: `make`. Standard workload: `make fetch-data` then `make run`, or
`./main TEM27623/TEM27623_M.mtx 100 0`. Arguments are the matrix path,
maximum iteration count, and verbose flag, parsed as in CUDA. benchmarks.yaml
has no additional test metadata for bicgstab. The exact standard dataset
was obtained and validated locally; smoke is not the standard workload.

The dataset comes from the URL in src/bicgstab-cuda/README. Only the M matrix
is extracted. Downloaded data is ignored by Git and is not bundled as code.
Archive SHA256: 960b358f624de9950ddcd8eab9119e675f489db8c93c5f338cb038822a706c51.
M matrix SHA256: 1a93ecb90d7f9e94cb899926e9c87b7a6f53cb42753e4b29a2926aabba5d1276.
It has 27623 rows/columns and 233546 stored symmetric-triangle entries.

`make smoke` uses the separately named smoke-cycle.mtx, a six-node positive
definite cycle with diagonal entries 5 through 10 and off-diagonals -1.
It requires multiple iterations and nontrivial ILU0 dropping. `make check`
tests a dense long-double masked ILU0 oracle, pivoted direct solves for the
preconditioner and arbitrary RHS, a two-step independent dense recurrence,
and a raw-triplet check of the fixture's analytical solution. `make
check-standard` performs the raw-triplet/known-solution check on the actual
TEM27623_M.mtx data as well. Expected solutions are not constructed by a
second call to the port's iterative solver.

Numerical behavior follows the executable CUDA source, including its
unconditional P=R copy at the start of every iteration. This differs from
textbook BiCGStab, which retains the prior P. The serial port preserves this
behavior rather than silently fixing the recurrence. All inputs, ILU0
factorization, sparse products, scalars, vectors, and reductions use double.
Initialization is deterministic without randomness: b=0.75*A*ones, then
x0=0. The stopping threshold is 1e-10 times the initial residual norm, with
the original strict-less-than tests. The final residual is recomputed from
b-A*x. The benchmark does not print PASS/FAIL or make convergence determine
its exit status; accuracy.cpp separately enforces finite numerical checks.

The parser accepts real symmetric coordinate Matrix Market files, mirrors
only off-diagonal entries, and prints the source header's doubled entry
upper bound. CSR entries are sorted by row and column for serial ILU0;
CUDA's parser sorts by row alone. The mathematical matrix is preserved,
but summation order and GPU library reduction/rounding can differ. Duplicate
coordinates and malformed files receive explicit errors; ILU structural
and numerical zero pivots fail with host diagnostics instead of vendor API
messages. No fill outside the original CSR sparsity pattern is introduced.
Forward substitution uses unit diagonal L; backward substitution uses
non-unit U. Norms use scaled sums of squares and contraction is disabled.

Real steady-clock timing surrounds the solver function, including its
temporary workspace, initial residual, verbose output, iterations, and final
residual check. Parsing, RHS preparation, and ILU0 are excluded, as in CUDA.
The source timing and final-error labels and verbose scalar labels are kept.
No GPU runtime, vendor sparse/BLAS libraries, concurrency, or SIMD intrinsics
are required. The original source notice is retained in NOTICE.md.

Independent accuracy tolerances: dense factor entries 1e-13 absolute;
preconditioned vectors and two-step iterates 1e-12 absolute; arbitrary-RHS
solution 1e-8 absolute; file-based analytical solution 1e-7 absolute.
The raw-triplet residual must satisfy the original relative 1e-10 threshold
with 1% allowance for independent long-double residual/reduction ordering.
Reported and independent residual norms must agree within
1e-12*max(1, norm(b)). These test allowances do not alter solver convergence.
