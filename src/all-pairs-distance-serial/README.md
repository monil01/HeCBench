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

Optional `ALL_PAIRS_CAPTURE=new-file` saves every actual byte/int input, the
full original CPU matrix, and each of the three final kernel matrices with
physical call counts. It uses exclusive creation and propagates I/O failures;
all capture I/O is outside kernel timing. Defaults and all repetitions remain
unchanged. The original scalar Hamming body is now a separate non-LTO C
translation unit, with an observable call counter; no repeated result is reused.

`./accuracy --capture new-file` independently reconstructs the complete seed2
glibc stream in attribute-major draw order. For every row pair it derives exact
Hamming distance from three category bitsets and integer intersection counts,
without the production attribute-mismatch loop. Every captured CPU and variant
output is compared exactly to that mathematics and the original int-input CPU
formula. This is actual-input coverage, separate from the controlled fixtures;
reduced repetition receipts are not claims that the full standard was rerun.
