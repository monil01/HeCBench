# Serial HEXCITON

`make run` is the original no-argument standard: FP32, `DIM=7`, `NUM=2048`, all
25 variants (including the empty kernel), `NUM_ITERATIONS=1001`, vector-layout
widths 4, 64 packages/group, 2 subgroups, 16-matrix chunks, warp padding 32.
There is no runtime argument parser: extra arguments remain ignored. The source
prints `NUM_WARMUP=1` but does not exclude it: all 1001 iterations are timed.

Only a standard host C++17 compiler is required. Make and CMake compile the four
complete translation units: main.cpp, kernels.cpp, utils.cpp, reference.cpp.
There are no authored templates, SIMD intrinsics/vector operations, threads,
offload runtime, vendor GPU dependencies, or result cache in this port.
`DOUBLE_PRECISION` explicitly selects the existing source FP64 branch; FP32 is
still the unchanged standard, not replaced to obtain accuracy.

All variants compute `-i * hdt * (H*S - S*H)` for every sigma matrix. The source's
distinct grouped temporaries, direct stores, loop permutations, compile-time
constant variants, AoS/SoA/AoSoA layouts, and manual-vector component arithmetic
are retained. Manual-vector bodies use explicit scalar lane loops. The final
chunked variant loads every logical subgroup/pair/cell before its shared-input
barrier boundary, then computes/stores, with guards for padded and partial lanes.
The readable reference helper is used only for the original validation step,
not substituted as the implementation for each benchmark variant.

Input is deterministic, not RNG/file-based: for matrix m and element e,
`S=(real_t(m)/NUM-real_t(e)/(DIM*DIM), real_t(e)/(DIM*DIM)-real_t(m)/NUM)`;
`H[e]=1.0-real_t(e)/(DIM*DIM)` with zero imaginary part. Source `hbar`, `dt`, and
`hdt=dt/hbar` expressions and real_t precision are unchanged. Output is reset
to zero before EVERY iteration, outside the steady-clock timed kernel call,
matching the original host-to-device copy. No repeat is skipped or cached.

The native program reports real measured per-variant/total seconds and the
original real_t sum of complex absolute deviations. It has no PASS/FAIL marker
or tolerance threshold; no such native success claim is invented. The name
`final_gpu_kernel` is retained as a source variant identifier, not a GPU claim.
For transformed layouts, that metric retains the source's adjacent packed-pair
interpretation. The independent audit separately decodes actual complex elements.

Repairs include the formerly truncated standalone kernel file, missing reset,
stubbed single-lane final kernel, and two masked source errors: variants 2/3 used
the wrong Hamiltonian imaginary column; variant 24 had a wrong imaginary-product
sign. These are invisible for default real H but fail genuinely complex fixtures.
Partial packages/groups/chunks now use padded zero storage and guarded complete
coverage. The default shape/layout/workload is unchanged. Invalid configurations,
allocation overflow, zero allocation and invalid alignment fail safely.

Private porting logs contain full native/FP64/CMake/SAN runs, byte comparisons of
all 100 full source stage arrays, independent higher-precision complex matrix
products, algebraic/known/tail tests and exact source-file/hash lists. The
independent test uses a documented forward-roundoff bound, not a widened native
tolerance (none exists). GPU execution was not performed; source comparison is
CPU execution/audit only. No GPU numerical-match claim is made.
