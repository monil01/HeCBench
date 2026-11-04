# GroupNorm plain CPU reference

This port preserves the complete `groupnorm-omp/main.cpp` FP32 forward and
backward pipeline. It uses standalone literal local extractions of
`groupnorm-cuda/reference.h` and the RNG/min/max helpers in `common.h`.
Repository BSD-3-Clause licensing applies; original files are read-only evidence.

```
make
make run
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/main 32 32 16 16 32 100
./build/main 32 128 64 64 32 100
```

Both recipes are original: B,C,H,W,groups,repeat. Contiguous NCHW layout,
groups of C/groups channels, raw FP32 `E[x*x]-E[x]^2`, FP32 epsilon `1e-5f`,
reciprocal `sqrtf`, per-channel affine mapping and all backward reductions are
unchanged. Each process calls `srand(0)` and generates all x, weight, bias, then
all dout via `rand()/(float)RAND_MAX*2.f-1.f`. This is host-libc-specific, not
cross-libc random bit portability. There are no external data files.

There is one untimed correctness forward/backward invocation, followed by
100 physical forward calls and 100 physical backward calls for each original
shape. **dweight and dbias accumulate across all 101 backward calls**; they
are not reset inside the benchmark. dx and forward outputs are overwritten.
No repeated-call caching, analytic repeat shortcut, threads, intrinsics, device
runtime or new template framework is used. Existing source benchmark/validation
templates remain literal. Compiler FP contraction is disabled to retain the
source multiply/add/subtract operator boundaries (no fast-math).

OpenMP reduction and atomic publication order are unspecified. The canonical
plain CPU projection is increasing b, g, pixel and channel order; it processes
every source logical iteration and finishes reductions before dependent loops.
This is NOT a pinned GPU reduction/atomic schedule or bitwise CUDA claim.
CUDA was manually audited read-only: its additional float4 forward variant,
cooperative-group reductions and rsqrtf are not executed by this OMP-derived
port. No GPU comparison was available.

Native checks retain absolute tolerance `1e-2f` for output/dweight/dbias,
and `1.0f` for dx, including the original finite-reference conditional and
print-only failure behavior. Native exit 0 alone is NOT an accuracy receipt.
The separate `check.cpp` executable links only the literal CPU reference,
never production. It reads EVERY observed field, checks independent glibc
additive RNG recurrence and exact float mapping, full bitwise source agreement
(including 101 actual reference backward calls), centered long-double
statistics, independent normalization and analytical differential operator,
initial and final affine gradients, center/energy and backward sum identities.
Final accumulated gradients are also tested against 101 times the ideal LD
gradient at the unchanged `1e-2f` absolute threshold; any accumulation error
exceeding it is a real reported failure, not silently relabeled PASS.

`fixtures.cpp` tests constant/asymmetric/zero-affine/single-pixel/multi-group
and non-power-of-two shapes, repeated accumulation, independent LD scalar-loss
finite differences for every input and affine field in small networks, and
source NaN/Inf propagation. High-offset raw-moment cancellation is explicitly
a source-quality diagnostic: the provided high-DC fixture gives FP32 variance
24 rather than the small centered variance. No clamp/stable-variance or
precision workaround is applied. Positive CLI values and source signed-index
limits are checked before allocation; malformed/zero/negative/groups/overflow
are errors, not reduced-work substitutes.

`GROUPNORM_CAPTURE=/owned/path` observes arrays outside timed regions. A tiny
per-group variance store and launcher counters expose actual production state
without feeding any captured data back into computation. All arrays x, dout,
weight, bias, output, mean, variance, reciprocal stddev, dx and initial/final
affine gradients are captured. Initial/final/reference/Make/CMake identical
fields share storage ONLY after whole observed byte comparison. A differing
snapshot fails rather than overwriting the old capture. This adds CPU
observation overhead; host timings are not GPU performance comparisons.

Focused validation (substitute the actual capture path and shape):

```
python3 source_audit.py
g++ -std=c++17 -O3 -ffp-contract=off check.cpp source_cpu.cpp -o /owned/check
/owned/check /owned/capture 32 128 64 64 32 100
```

The private log directory records all native/validator real exits, original
source SHA256 provenance, source freeze, both full-build run contracts, SAN,
budget and limitations. Only coordinator reviews and commits.
