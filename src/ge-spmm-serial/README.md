GE-SpMM serial reference
=======================

Build with `make`. CLI: `./main <matrix file> <tile row> <repeat>`.
The original standard target remains
`./main data/snap/amazon0302/amazon0302.mtx 8 1000`.
benchmarks.yaml has no additional ge-spmm test arguments/regex metadata.

`make fetch-data` downloads only the exact amazon0302 dataset from the URL
in the CUDA download_SNAP.sh and extracts it into the standard path. The
original is 262111x262111 with 1234877 pattern entries. A pre-existing file
under the CUDA standard path is only a 4x4 fixture; it was left untouched
and was not used as standard evidence. Downloaded data is Git-ignored.
Archive SHA256: f7fdd91d7e9133bae456a45c19135435defe2bb3285d6fafb9288c0f0fcfc84f.
Matrix SHA256: 7e96bc8bfddc34ff15de98d35101f7902b1624cc7556012ab15e79050513f2e5.
The source's conversion script assigns time-seeded random values, but the
benchmark discards every sparse value and sets A_data=1. The original
pattern file therefore preserves the effective standard matrix exactly;
running the nondeterministic unused-value conversion is unnecessary.

Inputs accept real, integer and pattern coordinate Matrix Market files.
Coordinates are sorted by row/column. For symmetric matrices, off-diagonal
coordinates are mirrored, self loops removed, and duplicates deduplicated,
matching readMtx/makeSymmetric policy. General matrices retain duplicates
and self loops. Sparse numerical weights, including zeros/signs, are
intentionally ignored: all entries become FP32 one. Dense B has exactly
256 columns, filled after srand(123) by float(rand()%100-50)/100. The libc
rand implementation determines the seeded sequence, just as in CUDA.

All four methods compute C=A*B in FP32. Feature tiles are 32,64,128,256,
matching the source's per-lane 1,2,4,8 output mappings. Row groups honor
tile_row; every output accumulates entries in increasing CSR order. Every
repeat recomputes the entire output. Ordinary arrays/loops replace GPU
shared-memory exchange and indexing; no concurrency, GPU APIs, explicit
SIMD intrinsics or external library GEMM is used. Source scalar golden
dot products and 1e-2 absolute validation tolerance are retained. Numerical
failure still reports FAIL on stdout with zero exit status.

`make smoke` uses three explicitly named fixtures: rectangular general
with duplicates/ignored values/empty rows, symmetric with loops/duplicate
mirrors, and a 37-entry row crossing the kernel's 32-entry load chunk.
These fixtures are not amazon0302. `make standard-bounded` uses the exact
original matrix with ONE repeat; it is not the unchanged 1000-repeat run.
`make check` tests all methods with tile sizes 1,3,8,32 against an independent
raw-COO integer-cent scatter oracle. `make check-standard` applies that
independent oracle to the actual standard matrix with tile_row=8.
Expected outputs are exact sums of input cents, divided by 100; they are
not a second call to CSR SpMM. FP32 drift is checked against source atol1e-2.

Real steady-clock timing includes repeat SpMM calls only, excluding input
parsing/initialization, scalar golden computation, output zeroing and
validation. The source timing labels/method numbers and PASS/FAIL shape
are preserved. Safe host diagnostics replace unsupported/malformed input
behavior, source symmetric compaction's out-of-bounds bug, and the source
infinite goto retry after a mismatch. Failures are reported once while all
four methods run; no fake PASS or fabricated timing is supplied.

The full standard repeat count takes many minutes on a CPU core. The initial
180-second attempt timed out, but the coordinator subsequently completed all
four original 1000-repeat methods on the exact standard graph: PASS, exit0.
Mean kernel times were241256.775,214467.036,204193.108,205490.665microseconds.
The independent raw-COO oracle also checks the actual standard graph.
Existing CUDA execution was unavailable due driver/runtime
incompatibility followed by its cleanup abort. See the private checkpoint
for exact evidence and LICENSE for retained MIT attribution.
