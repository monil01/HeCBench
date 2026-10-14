# Serial deredundancy reference

Build with `make`; `make run` retains the original command:
`./main i ../deredundancy-sycl/testData.fasta`. Options are paired `i input`,
`o output`, and `t threshold`; defaults are `testData.fasta`, `result.fasta`,
and float threshold 0.95. The original algorithm has no repetition argument.
Thresholds [0.8,1) select word lengths 4 through 7 using the original float
expression. Output contains the representative FASTA records, in the original
descending-length sort order. There is no native PASS/FAIL self-check.

The missing standard dataset was recovered from the existing sibling DVC
metadata, not generated: archive MD5 `21a95df12841f3a94dd58ddc21a9d8ec`, payload
SHA256 `82a95714f3679ae592c7f56a71d3b5512ff11a9eb5237a6d476b1ca18baf5621`.
Place the extracted `testData.fasta` here. Only the exact absent sibling path
above falls back to this local file; other missing inputs remain errors.
Dataset and generated binaries/results are ignored. Recovery provenance and
validation artifacts are in the matching private porting logs.

This is the complete single-thread host pipeline: FASTA load/sort, base mapping,
two-bit compression, k-mer indices and frequency table, composition screening,
k-mer filtering, tiled alignment, greedy representative assignment, and output.
Both source filter variants are supported: Make defines `OMP_REDUCE`, while
CMake exercises the original 128-lane partial/reduction variant sequentially.
No OpenMP runtime, accelerator toolchain, authored SIMD, threads, or cache is used.

Source semantics intentionally retained: U maps to T; other bases are excluded
from compressed alignment; indices retain the original valid-count-prefix sort
quirk (invalid sentinel windows can remain in that prefix). Composition and
k-mer filters use strict `>`; alignment uses `>= ceilf(raw_length*threshold)`.
Alignment is longest common subsequence (equivalently insertion/deletion edit
distance with substitution cost two), not substitution-cost-one Levenshtein.
Raw length, not compressed length, sets the required score. Float cutoff
expressions and integer/short score precision are unchanged; contraction is
disabled. No tolerance is added or widened.

Empty/malformed records and lengths outside 1..2999 are rejected to protect the
source's fixed 3000-element short alignment rows. Zero-valid-word and zero-base
inputs are handled explicitly. Usage and out-of-range threshold still exit zero,
as in the source; unreadable/invalid input, allocation and output failures exit
nonzero. The steady-clock timing covers the original processing region, not
FASTA loading or output I/O. GPU execution was unavailable: recorded source
comparison is a complete CPU logical-lane adapter, not a claimed GPU match.
