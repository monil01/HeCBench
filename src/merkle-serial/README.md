Serial CPU reference for merkle
==============================

`make run` retains the original no-argument workload: 2^20, 2^21, 2^22,
2^23 and 2^24 leaves, four independently initialized repetitions each.
`make smoke` explicitly runs 64, 128 and 256 leaves once. `make check` runs
an independent Python arbitrary-precision oracle on every smoke intermediate
node, field arithmetic edge/random cases, and general hash lengths 0..33.
Python is used only for verification; the benchmark needs only a C++17 host
compiler. GCC/Clang's unsigned 128-bit integer extension replaces mul_hi.

Inputs retain std::mt19937(19937) and the original inclusive uniform uint64
distribution [1, 2^64 - 2^32 + 1]. There are no external datasets. Timing uses
steady_clock around the entire tree computation, excluding allocation,
initialization, printing, and checking. Each repetition computes all N-1
internal nodes. The output banner/table/timing labels match CUDA; the original
has no PASS/FAIL self-check, so normal benchmark output adds none.

Important source semantics: CUDA advances each merge input by
DIGEST_SIZE >> 1, i.e. two field elements, at both leaf and intermediate
levels. This overlaps neighboring eight-element input windows and is preserved
exactly rather than replaced with conventional Merkle indexing. Node zero is
unused. DEBUG/VERIFY builds retain the 256-leaf, one-repetition workload and
numeric node dump; the unused node-zero slot is deterministically zero instead
of dumping uninitialized device memory. Explicit --smoke [--dump] is added;
unrecognized arguments report usage (the CUDA program ignored arguments).

The modular add/reduction, row reduction order, inverse-S-box multiplication
chain, 12-lane state, seven rounds, full MDS matrix and both round-key tables
are preserved, including noncanonical uint64 representations. Diagnostic raw
outputs match the unchanged CUDA helper sources compiled for the host. The
separate Python oracle instead uses canonical arithmetic, matrix dot products,
and pow(x, inverse_of_7_mod_P_minus_1, P). It traverses nodes in descending
heap order to independently check the production level-by-level traversal.

GPU execution remains unavailable on this machine: no /dev/nvidia devices,
nvcc, nvidia-smi, or libcuda found, and the existing CUDA binary exits 139.
The host diagnostic comparison is not a GPU comparison. After an initial
300-second timeout, the unchanged full standard run completed all five sizes
with four repetitions each, including 2^24 leaves. Large standard sizes are
not represented by smoke results. Detailed logs are in the benchmark-specific
manifest/checkpoint.
