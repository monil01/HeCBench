# Serial AIDW

`make && make run` retains the original Make workload: `./main 100 1 100`.
Arguments are point count in units of 1024, verification enable (any nonzero
integer, including negative, as in the actual source), and physical
kernel repetitions. Thus the standard has 102400 data and interpolation points,
100 complete calls of **each** naive and tiled variant, both original untimed
warmups, and the original CPU-reference evaluation. No external data is needed.
The smaller YAML test is not used in place of this standard.

The source algorithm is preserved from `../aidw-omp/main.cpp`, audited against
`../aidw-cuda/main.cu` and `../aidw-cuda/reference.h`. It uses `srand(123)`, three
interleaved draws per data point, two per query, then one per supplied average
distance. These average distances are random **inputs**, not newly computed
nearest-neighbor distances. Expected distance, normalized statistic, cosine
membership, all six fuzzy power branches, half power applied to squared
distance, and ordered numerator/denominator accumulation remain FP32. The
source branch above membership 0.3 starts from **a1**, not a2, including the
resulting discontinuity. It is not replaced with textbook IDW.

The tiled solver explicitly executes every team and active lane. Each tile's
loads complete before any consumer, and every consumer completes before the
next tile overwrites storage. Standard CLI dimensions are complete 256-element
tiles. For non-CLI fixture tails, only valid input entries are consumed and
inactive output lanes still participate in loading. This bounds the source's
otherwise undefined partial-tile accesses/divergent barriers; it changes no
standard pair, arithmetic, or accumulation order.

The original absolute tolerance **EPS=1** and stdout/timing labels are retained.
Native validation now rejects nonfinite values and returns failure instead of
unconditionally returning success. Final timed outputs are also checked outside
timing. Exact zero distance intentionally retains the source `Inf/Inf -> NaN`;
tests distinguish this from the independent mathematical coincidence limit.
No unrequested limiting-value or alternate interpolation rule is used.

Kernels are in a separate translation unit, without LTO, so every timed call
executes physically with no result cache. Host builds use ordinary FP32 math
and `-ffp-contract=off` for deterministic written operation order. Original
accelerator builds use vendor fast math; their source permits EPS=1 drift.
No GPU is available: GPU agreement is **not** claimed.

`make check && ./check` runs bit-exact source CPU comparisons, complete trace
comparisons, independent geometric-distance/inverse-power mathematics with
double weights and long-double sums, convex bounds, constant-plane/symmetric
geometry/closed-form cases, singular diagnostics, and tile-boundary fixtures.
Higher precision is confined to tests, never production interpolation.

`AIDW_DUMP=/absolute/owned/path ./main ...` additionally captures actual inputs,
the native literal CPU reference, both warmup outputs and their per-query
statistics/power/sums, and both final timed outputs. Capture and comparisons
are outside timed regions; timed calls do not receive trace buffers. `./check
state.bin` audits **every** captured input using an independent glibc RNG model,
all actual source/variant output bits and traces, and an independent all-pairs
mathematical result for every query at unchanged EPS=1. It does not rerun the
production function as an oracle. Full-state checking takes substantial time.

Standalone CMake builds `aidw-serial` and `aidw-serial-check`; CTest runs the
bounded mathematical/source tests. Private logs/checkpoints record full-native
progress and source audit limitations. A full-native run in progress is not a
numerical PASS until its native and all-array mathematical checks finish.
