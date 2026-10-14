# Serial RANSAC first-order flow

`make run` preserves the original authentic 5,922-vector input, 512 logical
blocks, 256 lanes, 2,000 random models, five warmups and 1,000 repetitions.
Every repetition regenerates models, evaluates all vectors for every valid
model, and selects candidates; no answers are cached. Timing includes the
warmups as in the original. Initialization uses the original `srand(123)` and
4,000 random indices. Source integer expressions, separate truncation of each
FP32 product, strict convergence cutoff and best-model tie behavior are retained.

Host worker partitions and device blocks/lanes execute sequentially. Integer
outlier reductions are exact; candidate ordering is deterministic block-major
rather than the accelerator's nondeterministic atomic order. Native source
verification and `Test Passed`/failure text and status behavior are retained.
The source best-model checker compares candidate count and minimum outliers,
not model identity in a tie. No GPU runtime comparison is claimed.

Portability guards reject malformed counts/rows/extra input, invalid iteration
or launch fields, and coordinates beyond +/-2048 or displacement beyond +/-64:
the retained source integer polynomial has otherwise undefined overflow for
unrestricted integers. Authentic input coordinates16..735/displacements<=16
are unchanged. Missing allocation/input/output errors fail; invalid source CLI
fields are rejected instead of entering undefined execution. `-t` selects
logical host partitions only, never actual threads.

`RSC_SERIAL_DUMP=/absolute/path` optionally writes the actual final candidate
count, all 8,000 FP32 model parameters, and both 2,000-element candidate arrays
outside timing. This does not skip computation or modify initialization.
Local support helpers retain their original license and source verifier.
