Plain serial CPU TPACF reference, derived from ../tpacf-cuda.

Build with `make` or standalone CMake. `make run` preserves the original
97178 requested points (rounded down to 97176), 100 random catalogs,
5 bins/decade, 1..10000 arcminutes, and 10 jackknife regions. No repeats
or computation stages are omitted. It needs authentic catalogs in
`data/small/Datapnts.1` and `data/small/Randompnts.1` through `.100`.
The original data archive URL is documented in ../tpacf-cuda/README.
Catalog data and generated artifacts are intentionally not tracked.

RA/declination are parsed as float, Cartesian coordinates and bin boundaries
as double, and counters as signed 64-bit integers. Supplied five-column
Cartesian catalogs are supported. There is no generated input or RNG seed.
Fused multiply-add contraction is disabled for ordinary host dot products.

This port preserves the existing CUDA benchmark's observable conventions,
including its quirks: 30-slot bin offset, overwritten final boundary,
underflow bin 0, ignored diagonal/triangle bin 31, jackknife attribution to
the smaller point index, and the source padding corrections. In particular,
DD correction uses the random catalog padding even when data/random sizes
are unequal. The final outside-range output row retains the source index
`nbins+1`. These conventions should not be confused with a redesigned
statistical jackknife estimator.

Real pair dot products are enumerated directly. Constant zero padding and
ignored-triangle assignments are counted algebraically, producing exactly
the same histograms without allocating a packed 16384-square tile. Histogram
aggregation, leave-one-region-out rows, RRS reuse, and correlation computation
remain intact. The source reads 63 boundaries from a 31-element allocation;
this port safely allocates/initializes all 63. Missing, short, malformed, or
nonfinite catalogs fail instead of reading uninitialized memory.

Timing retains source labels and scope: separate DD, RRS, DRS and file I/O
times; DONE includes parsing, initialization and histogram compilation,
and excludes writing the results file. The original has no PASS/FAIL check.

Validation evidence and independent oracles live under
`.porting-state/porting_logs/tpacf-serial/`. All 64 integer histogram bins
are checked exactly. Floating correlations use the required tolerance
`1e-3 * max(1, abs(expected))`. The full standard workload was attempted
with authentic local TPACF catalogs but stopped after 60 seconds; completion
is explicitly deferred. Reduced real-data and synthetic tile-boundary smoke
tests are separate evidence, not substitutes for standard completion.

## Completed full-standard validation

The original standard run completed with exit 0 in 18052.709951 seconds. Final output shape, integer conservation, jackknife identities, RR reuse and correlation checks pass. These do not independently prove every full-standard bin; independent small/tile cases and source audit remain the numerical evidence. GPU execution remains unavailable.
Earlier bounded timeouts and runtime estimates above are historical; they no longer indicate pending standard validation.
