# Serial Triad

`make run` keeps the original `./main --passes 100 -v`, nine tile sizes
64KB through 16MB, 4,194,304 FP32 values, scalar 1.75, and seed 8650341.
Make/CMake are standalone host builds. The original expression `A+scalar*B`
runs in a separate translation unit with no LTO or contraction. Original
options, timer, tiled stream selection and half-array self-check remain.

Important source limitation: BOTH the OMP and CUDA originals initialize
`crtIdx` OUTSIDE the pass loop. The first pass traverses the vector; later
passes compute only the first tile. This serial port deliberately preserves
that behavior, not a redesigned reset-per-pass STREAM benchmark. At 100
passes this means 1,402 kernel calls and 866,598,912 element updates across
all nine tile sizes, NOT 100 complete vector traversals per size. Original
GFLOPS/bandwidth formulas still assume full passes and therefore overstate
actual work. Their labels are retained for output compatibility, not an
endorsement of those performance estimates. There is no GPU transfer or
asynchronous execution measurement in this serial reference.

Added positive-int pass parsing, allocation, optional I/O and failure-status
guards do not change arithmetic. Only the initialized 4,194,304 entries of
each oversized source allocation are used/captured; unused allocation tails
are not numerical evidence. `TRIAD_STATE_DIR` optionally captures ALL seven
active arrays per case after timing: A0/B0/C0/A1/B1/C1/assembled host output.

`make check` tests original source expressions, known affine results, an
independent wide two-rounding oracle, offsets/canaries, repeated calls and
the 48-bit drand48 recurrence. `./accuracy --check-dir DIR 100` scans every
captured field, regenerates every actual RNG input, checks alternating tile
ownership, unwritten-zero lanes, all output rounding and whole-half symmetry.
Independent real-affine error uses the fixed default tolerance
`1e-3*max(1,abs(ideal))`; source/control bit comparisons are exact. Native
half-symmetry alone is not a complete accuracy test. No measured GPU parity,
cross-platform Windows RNG equivalence or full-pass performance claim.

Original UT-Battelle/SHOC license and named-author comments are retained.
