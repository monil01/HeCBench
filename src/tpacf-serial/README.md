Plain serial CPU TPACF reference, derived from ../tpacf-cuda.

Build with `make` or standalone CMake. `make run` retains 97178 requested
points (rounded down to 97176), 100 random catalogs, 5 bins/decade,
1..10000 arcminutes and 10 jackknife regions. No catalog or stage is
omitted. It requires authentic data/small/Datapnts.1 and Randompnts.1
through .100. The primary archive URL is in ../tpacf-cuda/README.

RA/declination and angular parameters use float; Cartesian coordinates
and thresholds use double; histogram counters use signed 64-bit integers.
Five-column Cartesian catalogs are supported without normalization.
Original global FP32 math overloads are retained through <math.h>.
Fused multiply-add contraction is disabled for ordinary host dot products.

Source-backed corrections remove padding from the actual waterfall bin
for dot zero, and DD removes its own data padding. The computed final
cosine boundary is retained. Real overflow uses bin 31; ignored diagonal
and triangle assignments use the separate reserved bin 63. The printed
outside-range row reads real overflow bin 31. Strict dot<boundary ties,
the 30-slot offset, input rounding, all requested catalogs and all source
computation stages are retained.

Jackknife rows retain the original row-owned subhistogram algorithm:
each unordered pair belongs to its smaller endpoint's row group, and
DD[k]/DRS[k] subtract that group's subhistogram from the total. RRS is
reused. This is not a claim of equivalence to deleting every pair incident
to a spatial point region, or of statistical estimator quality. That
intended-contract distinction remains explicit in verification evidence.

Real pairs are enumerated directly. Padding and ignored entries are
counted algebraically, without a packed 16384-square allocation. The
original copies 63 boundaries from a 31-element allocation; serial safely
initializes all 63 slots. The qualified private source reference copies
only the 31 thresholds actually read. No raw undefined CUDA execution,
GPU instruction ordering or historical GPU identity is certified.

The original driver has no mathematical PASS/FAIL validator. Independent
verification must check every actual input component and every raw,
compiled and printed numerical result. Counts are exact; floating output
uses 1e-3*max(1,abs(expected)). Before-repair failures, stronger diagnostics
and old source snapshots are preserved under .porting-state and /tmp.
Current source/finite agreement alone is not whole-port numerical credit.

Timing retains separate DD, RRS, DRS and file-I/O labels. DONE includes
parsing, initialization and histogram compilation, excluding result-file
writing. Some original usage/error paths return zero.

Historical full-standard native execution finished with exit zero after
18052.709951 seconds. Its shape/invariant checks did not independently
prove every full-standard bin. Earlier bounded timeouts remain failed
evidence. Reduced complete numerical profiles are separate evidence;
there is no independently certified full-standard numerical result.
