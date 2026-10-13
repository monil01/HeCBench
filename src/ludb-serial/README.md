Ludb serial reference
=====================

Build with `make`; `./main <repeat>` preserves the original CLI.
`make run` remains `./main 1000` on 10000 matrices of size 48x48, default
float32. `make main-double` builds the source's optional DOUBLE_PRECISION
mode, with float64 storage/arithmetic and its original 1e-15 tolerance.
The float32 tolerance remains 1e-6. No external input files are required.

Initialization is exactly the source's column-major row-then-column draw
order, srand(12345), 1 + DATA_TYPE(rand())/DATA_TYPE(RAND_MAX), followed by
adding N to each diagonal. There are no replacement fixtures or downloads;
the source's only URL explains LU, not input data.

The port performs complete batched partial-pivot LU with in-place L/U storage,
unit diagonal L, base-1 pivot indices and first-zero-pivot info semantics.
It uses left-looking Crout elimination and compensated dot summation in the
same DATA_TYPE; production never promotes float to double or double to long
double. Row swaps update the full matrix, including previous L columns.
This stable CPU algorithm replaces the opaque cuBLAS getrf operation without
claiming bit-identical vendor reduction ordering. There are no GPU libraries,
OpenMP, threads or explicit SIMD instructions.

Each iteration restores original input outside the timed region. The first
factorization is warmup; subsequent repeat calls are timed with steady_clock.
Allocation, random generation, input restoration and verification are excluded.
Timing retains `Average kernel execution time : ... (us)` and measures an
actual full-batch factorization, not one matrix or a projected runtime.

All source progress, precision, pivot, verification, singular and final
TEST SUCCESSFUL/TEST FAILED labels are preserved. L/U and P are explicitly
decoded, and P*A and L*U are multiplied in the original DATA_TYPE/i,j,k order.
The source per-entry relative tolerance is unchanged, including its behavior
of skipping zero reference entries. Independent tests check zero entries too.
Nonfinite reconstruction values explicitly fail. Pivots remain base-1 internally
rather than being destructively decremented during P construction; P is the
same permutation. Invalid repeat counts and illegal info values fail clearly.

Separate bounded validation
---------------------------

`make smoke` builds smoke-main at N=8,BATCH_SIZE=8 and runs repeat=3.
`make check` builds float/double tests: independent long-double P*A-L*U
reconstruction, known linear-system solutions, pivot-demanding/tie matrices,
exact singular matrices and eight original seeded 48x48 matrices. No second
factorization call or production multiply/checker generates expected results.
It also runs the separate double-precision smoke binary.

`./main 1` and `./main-double 1` retain all 10000 original 48x48 matrices and
perform warmup plus one measured factorization. These bounded full-batch
checks do not prove completion of the standard 1000 repetitions.

benchmarks.yaml lists ludb but supplies no test args/regex/timeout override.
Consult the worker manifest/checkpoint for the actual standard timeout and
missing-GPU comparison outcome. No smoke or missing-library condition is
reported as a passing full standard run or successful GPU comparison.
