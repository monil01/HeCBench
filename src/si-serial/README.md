Plain C++17 reference for `si-cuda` (source license: GPL-3.0, see
`../si-cuda/LICENSE`). No accelerator, OpenMP, BLAS or third-party library
is required by the port. The Zipf sampling formula retains its separate
MIT notice in `ZIPF-LICENSE`.

`make run` retains the CUDA Makefile's exact standard generator arguments:
`--iterations 100 --universe 1000 -k 1000`, followed by both generated
ascending and descending input files. These are the benchmark's generated
standard data, not replacement fixtures. No data archive or DVC URL is
specified for this benchmark. The original generator restarts mt19937_64
with seed 19937 for every set, so the standard sets are all identical.
On the verified GNU libstdc++ platform both files have SHA256
`67fca17539a854e33044ad98ef5608baa5f0895ca32d32290fee843ce62961ed`.
Standard C++ random distribution output can differ between standard-library
implementations; the checksum is specific to the tested environment.

`make smoke` is separate: 7 sets, universe 1000, 10 draws, partition 3.
`make check` uses an independent Python integer-set intersection oracle for
every standard result plus varied, explicitly synthetic fixtures. It also
enables the optional C++ sorted-set merge checker for all computed entries,
including diagonal and lower entries within self tiles.

The main CLI remains `--input PATH [--output PATH] [--partition N]` with
partition default 10000. Both `--name value` and `--name=value` are accepted.
`--help` prints usage. `--check` adds an actual accuracy check after timing;
the original has no self-check and ordinary runs therefore print no PASS.
Output retains `(one-based-set,one-based-set): float-count`, original tile
pair ordering, and the exclusion of self pairs. All tile products are
computed, even when output is omitted. Duplicate input elements count once.

The generator supports the original uniform/normal/Bernoulli/Zipf choices,
parameters, default seed, per-set reset, shifted bitset-to-vector conversion,
binary file ABI and ascending/descending output filenames. The decorative
progress bar and unused default Zipf parameter construction (which sums
billions of terms even for uniform generation) are omitted. Neither affects
sampling or output bytes. Its original bitset is indexed using draws from
1 through universe despite having only universe bits. Undefined/out-of-range
draws are explicitly rejected, not clamped or resampled. Valid draws preserve
the original data, including its one-element index shift. The main reader
preserves the native LP64 binary layout (u32 cardinality, u32 universe,
u64 total, u32 sizes, u32 elements) and rejects malformed inputs.

The computation populates zeroed FP32 indicator matrices, multiplies every
upper-triangle tile pair with serial scalar loops, and clears the matrices
between tiles. Accumulation is FP32 in ascending universe order, with no
fast-math flags. Binary intersections up to 2^24 are exactly representable;
larger intersections may differ with floating-point reduction order and
have not been exercised. `--check` demands exact equality to the integer
oracle rounded to float and will report any such difference honestly.

CUDA's partial final B tile uses B.length as its GEMM input/output leading
dimension but partition when populating input and writing counts. This port
uses partition consistently, correcting that source bug. Full-sized tiles
preserve the CUDA matrix layout and arithmetic. Empty collections and
invalid partition/input/output conditions are handled explicitly.

The original box-shaped metadata and timing tables are retained; GPU labels
become CPU labels. Steady-clock timing covers matrix population, all tile
multiplications and clearing, excluding file I/O, host allocation and
verification. CUDA device allocation/copies/teardown have no CPU equivalent.

Evidence, original-generator byte comparison, unavailable CUDA comparison,
iteration records and checkpoint are in
`.porting-state/porting_logs/si-serial/` at the repository root. The generic
coverage verifier was reviewed but not invoked: it cleans/builds existing
CUDA files, and its argument discovery does not account for this benchmark's
release-relative input files. The isolated unchanged-source CMake attempt
is the read-only CUDA comparison attempt instead.
