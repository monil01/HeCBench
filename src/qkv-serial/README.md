qkv serial reference
====================

Build with `make`; `make run` runs selections 1, 2, 3, and 4, each with the
unchanged CUDA defaults B=4, T=1024, C=768, OC=2304, repeats=100. The default
invocation `./main` selects kernel 1. No benchmarks.yaml test metadata exists.
All entries compute out[b,t,o] = bias[o] + sum_k inp[b,t,k]*weight[o,k].
Initialization uses srand(0), then C rand() in input/weight/bias order and
the source float expression rand()/(float)RAND_MAX*2.f-1.f.

Optional bounded invocation: `./main kernel B T C OC repeats`.
`make smoke` uses B=2,T=3,C=33,OC=19,repeats=2 for all selections. This is
explicitly separate from the standard run. These dimension arguments extend
the CUDA CLI (which takes only kernel); defaults are never reduced. Strict
positive integer parsing and checked size products reject malformed inputs.
Kernel 4 safely extends the GPU kernel's tile assumptions to partial tiles.

Float32 inputs, weights, bias and accumulation are retained. TF32 is disabled.
Selections 1 and 4 use explicit float fma, matching default CUDA contraction.
Selection 4 retains the thread-dependent rotation of each 32-channel chunk.
Selections 2 and 3 use increasing-channel float32 multiply/add and then bias,
representing the SGEMM plus bias and cuBLASLt bias epilogue respectively.
Vendor-library reduction trees are unspecified; bitwise identity is not
claimed. No GELU is enabled in the source. The bias-null paths are supported.

To make the full serial workload feasible, weights are copied to a transposed
host layout before timing; output channels are processed in small blocks.
These changes preserve each output's accumulation order. There are no threads,
parallel runtimes, GPU headers, BLAS calls, or explicit SIMD intrinsics.
The compiler may auto-vectorize independent outputs. `HOST_FLAGS=` disables
the Makefile's optional native instruction selection; CMake uses generic flags.
Fast math is not used and implicit contraction is disabled.

Every output is checked independently before and after timing using double
dot products over the original row-major weights. This intentionally strengthens
the CUDA self-check's float CPU oracle; its 0.1 + abs(reference)*FLT_EPSILON
tolerance and success/mismatch labels are retained. Nonfinite actual results
are rejected. The CPU device label replaces the GPU device name. Each of the
100 computation calls is measured with steady_clock; allocation, initialization,
transpose and validation are outside timing. Reported ms is the measured mean.

`make check` checks every output on exact dyadic inputs, with and without bias,
for 130 rows, 65 input channels and 137 output channels (partial tiles and tile
boundaries). It also checks exact finite-difference weight derivatives and the
kernel 4 scalar CUDA accumulation order on non-dyadic random data.

`python3 -B cross_verify.py` imports the repository verifier's environment and
canonical comparison rules, compiles the unchanged CUDA sources into the owned
porting-log directory, and attempts standard runs for all four selections.
It writes no coverage database and does not clean/build another model directory.
Exit 2 means GPU comparison unavailable, not numerical success. Matching stdout
alone would only establish matching self-check behavior, not bitwise outputs.
