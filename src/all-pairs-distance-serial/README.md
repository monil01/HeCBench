# Serial all-pairs distance

Plain-C Hamming distance for the original 224 instances, 4096 attributes and
three 10000-repeat kernel paths. `make run` retains source initialization,
timing boundaries, CPU reference and three PASS/FAIL verdicts.

The CUDA register/atomic, shared-tree and CUB reductions all sum exact
nonnegative integer mismatch counts, bounded by4096. Sequential accumulation
therefore replaces each reduction exactly; every repeat recomputes every pair
and attribute, with no result caching. The source CPU int-data/transposed-index
implementation independently checks each path. Symmetry makes the source's
different output index orientations equivalent.

`make check` verifies150528 outputs against three analytic datasets, including
constant, ternary stripes and partial binary stripes. ASan/UBSan and standalone
CMake pass. Original standard completed all30000 sweeps, three PASS verdicts;
compiled loop backedges confirm repeats were retained. Compiler vectorization
is allowed; there are no authored SIMD intrinsics, threads or GPU dependencies.

Source CUDA/OMP equations/contracts audited read-only; no GPU execution claim.
