WMMA serial reference
=====================

Build with `make`. Run `./main <implementation> <M> <N> <K> <repeat> <verify>`.
`make run` preserves all twelve workloads from the CUDA Makefile, including
30 untimed warmups and 100 timed repetitions. There is no test-argument or
success-regex contract for WMMA in benchmarks.yaml. The largest defaults
are deliberately retained and are very expensive on one CPU core.

`make smoke` is separately bounded: four smaller shapes with three timed
repetitions (still 30 warmups). It is not a substitute for the full default
workload. `make check` uses an independent exact int64 dot-product oracle on
the deterministic source inputs and additional varied small integer inputs.
The benchmark self-check uses a separate scalar FP32 reference derived from
CUDA reference.h, with the source epsilon-times-10 relative error metric.

Inputs A and B contain only signed integers from -12 through 12, all exactly
representable as IEEE binary16. int16_t stores their exact numerical values;
this is not a general-purpose half implementation. Products and accumulation
are FP32, with contraction disabled. B is filled linearly as K by N and then
consumed with the source's column-major indexing, B[j*K+h]. C and D are
row-major. Alpha is 0.5f and beta is 2.0f. No library GEMM, concurrency, SIMD
intrinsics, or GPU runtime is used.

Implementation 0 covers 16 by 16 tiles and computes the C epilogue after
each K fragment. Implementation 1 covers floor(M/64) by floor(N/64) blocks,
each with sixteen 16 by 16 fragments. Like CUDA, its permissive size check
accepts multiples of 16 that are not multiples of 64; uncovered D values
remain NaN and the self-check reports FAILED. Unknown implementation IDs
perform no computation, matching CUDA dispatch. Unsupported sizes report
`Unsupported size!`; verification failures retain the source's zero exit
status and must be detected by their `FAILED` stdout label.

Within each GEMM call, actual byte-identical sixteen-row blocks of A and B
are classified. A previously computed tile is copied only when its C tile is
also byte-identical, including signed zero and NaN payloads. Otherwise the
original fragment loops compute it. C/D aliases disable reuse. Classification
and results are local to that call: no cache spans warmups or repetitions.
Every output is written, and representative tiles preserve FP32 increasing-K
accumulation and implementation 0's per-fragment epilogue. Both implementation
launch traversals and intentionally uncovered remainder tiles are retained.

The refinement passed 6610944 bit-exact comparisons against the original
loops (including changed calls, nonuniform inputs, C variation and aliases),
ASan/UBSan checks, and 167772160 independent exact-int64 output checks on both
actual 4096 and 8192 shapes. This conditional reuse changes actual arithmetic
work on repeated inputs; printed TFLOP/s is nominal dense-equivalent throughput.

Steady-clock timing covers only repeated GEMM computations. Initialization,
warmups, and the reference check are excluded. CSV labels/fields are retained;
device initialization and kernel launch messages are renamed for serial
execution. CUDA's opaque tensor-core summation order is represented by
increasing-K FP32 accumulation; bitwise equality on arbitrary inputs is not
claimed. For the default initialized values, products and sums are exact
through the largest K in the run target.
