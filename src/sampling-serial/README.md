# Serial sampling

`make && make run` runs the unchanged original standard `./main 100`:
exact/sample rows `(1000,0)`, `(0,1000)`, `(1000,1000)`, each with 2000
columns, 10 background rows, alternating 11/10 selected columns, seed 1234.
Every iteration allocates, initializes, computes, checks and frees the original
full arrays. No input download is needed: all data are source-defined.

The existing templated OMP kernel is retained with explicit block/lane loops.
Each lane has the same private initial seed and retries occupied columns using
the original uint64 LCG. Ascending lane order defines a deterministic legal
atomic schedule. All selections finish before complement/scatter (the original
barrier). Every column lane uses the original `min(256,ncols)` stride. Exact
scatter covers every exact row. No runtime stubs, threading, SIMD intrinsics,
device code, new templates, cached iterations or oracle production path remain.

Precision and source quirks:

- Data/masks remain float; RNG output remains double, with the original unsigned
  64-bit multiply/add and modulo 2^63. A raw output rounded to exactly 1.0 is
  unchanged; only its unsafe index `ncols` is mapped to `ncols-1`. No extra draw.
- The original mixed sentinel multiplies signed ints to 4,000,000,000 (undefined
  overflow). We explicitly preserve this host's int32 wrap value -294,967,296
  before conversion to float; other cases retain 2,000,000,000. This is not an
  assertion that undefined source arithmetic has a portable mathematical value.
- The source sampled-mask check stops halfway (or runs zero times for mixed
  input); it now checks every pair. Native bool failures now return nonzero.
  Scatter counts and exact comparisons remain unchanged; no tolerance is added.
- Invalid/nonpositive/out-of-int-range repeats and allocation failures return 1.
  Successful stdout still has exactly three original timing lines, no PASS label.

Timing encloses exact and sampled kernels only, with setup/checking/free excluded.
Private validation evidence, source-derived staged CPU comparison, independent
LCG/row-major gather/weighted identities and boundary fixtures are in
`.porting-state/porting_logs/sampling-serial/`. GPU execution is unavailable;
source-audit/CPU equivalence is not GPU runtime or race-order parity.
