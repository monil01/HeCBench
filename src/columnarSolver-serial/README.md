# Columnar transposition hill-climber, serial reference

Plain C++ lowering of the original OMP/CUDA kernels: 32 teams of 32 lanes,
each seeded independently using the original repeated LCG initialization and
running all 150,000 hill-climbs. Shared bigram scores are copied before each
team. Every shuffle, dynamically reevaluated mutation-loop condition, cyclic
block/rotation, uneven-column decrypt, source-order FP32 score and strict
accept/revert operation is retained. The final best candidate is checked
against all 397 characters of the original plaintext. No concurrency, stubbed
lane indices, generic cipher solver, iteration caching or FP64 production.

Build with `make`; the original standard is `make run`. Its input path remains
`../columnarSolver-cuda/data`; if that exact default is absent, only the owned
`data` is tried. Restore authentic data from the original DVC archive:

`https://hecbench-geekdude.s3.amazonaws.com/files/md5/bb/cba6be85e7d0d1cf26a58d76fea8d0`

Archive MD5 bbcba6be85e7d0d1cf26a58d76fea8d0, length6100bytes; extracted
`data` SHA256 0f82eade75ec3aa52a6f31a6bc025235022dc6a1c7eab019c600647fb8fc2905.
Do not commit the input or restore it over another backend's files.

Safety deltas: the original two-byte `%s` target overflows its NUL terminator;
use a bounded three-byte parser and require all676 finite lowercase bigrams.
Scores outside `CAP/(2*397)` are rejected so the source first-best sentinel
and finite accumulation remain valid; authentic scores are below42. Duplicate
entries retain source last-write semantics. Checked allocation/I/O/index guards
reject invalid domains without changing valid inputs.

The raw LCG can round to1.0f. Its values and draw counts remain unchanged;
only direct key-array indices that would become30 are bounded to29. Cyclic
modulo indices, branch values, hop counts and rotation lengths are NOT clipped.
This explicitly defines an otherwise out-of-bounds source endpoint; comparison
is not a claim of reproducing undefined source memory or measured GPU results.

`make check` exercises every seed/lane with a separate inverse-rank/prefix
decoder, modular-64bit RNG and independently represented swaps/rotations. It
also recovers the known plaintext key independently and tests the RNG endpoint.
The original native PASS/FAIL text and return0 convention are preserved.
`COLUMNAR_SERIAL_DUMP=/absolute/prefix` optionally writes every final candidate,
score, initial seed and the bigram table to `.results.bin`, outside timing.

Original main-file GNU Free Documentation License copyright notice is retained.
