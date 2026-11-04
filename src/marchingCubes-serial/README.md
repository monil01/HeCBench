marchingCubes serial reference
=============================

Build with `make`; standard `make run` retains the original `./main 100`.
`make smoke` runs one iteration at the same fixed N=1024. `make check` runs the
independent geometric oracle. No dataset or accelerator library is required.

All five CUDA stages are retained: level-one sampled min/max, compaction,
level-two sampled min/max, compaction, then triangle generation. Only triangle
generation is timed. Every repetition recomputes the hierarchy and rendering
simulation. The source stores counts and sums, not a mesh; this port does too.
Lookup data are copied verbatim from marchingCubes-cuda/tables.h after a CPU
uchar4 type declaration. The unused seeded RNG never contributes input.

The field intentionally uses z for both yf and zf. The original eds bit mask
also swaps the x/z boundary ownership tests. Both quirks are retained; this
is a reference for the benchmark computation, not a repaired meshing algorithm.
An unused far corner of the CUDA shared value grid is initialized here.
Undefined unused shuffle lanes are replaced with scalar reductions over valid
samples. Compaction and atomic reservations use ascending block order and
x-fastest thread order, making sums deterministic. GPU scheduling can change
its reservation order, triangle index sum, and float coordinate sums; the
original stdout exposes only exact counts. Float contraction is disabled.

The original four count constants and output labels are preserved. An untimed
count oracle also derives the gold for dimension-only verification copies:
it enumerates conventional edge endpoint signs and triangle-table lengths
from the double-precision analytical field, without packed edge/rank data.
At N=1024 that oracle must additionally match the original four constants.
The rendering kernels, float arithmetic and timed region are unchanged. The CPU
also checks finite coordinate sums on every repetition and exits nonzero on
FAIL. Nonpositive, malformed, negative and overflowing repetition arguments
are rejected (CUDA's atoi contract has undefined/invalid behavior there).

verify.cpp independently enumerates the double-precision analytical field,
all hierarchy ranges, edge endpoint signs and per-block vertex insertion
ranks. It reconstructs all 256 packed distinct-edge entries from conventional
edge endpoints and triTable lengths. It uses the original triangulation table
to preserve ambiguous-case triangulations, but does not use the production
packed owner table or prefix logic to construct expected geometry. All
selected blocks and the global index checksum are checked. Range comparisons
use 2e-6 relative-to-max(1,abs(expected)); coordinate comparisons use 1e-3
per block. An analytical zeroPoint example uses absolute tolerance 1e-6.
These tolerances compare float source arithmetic to double geometry; integer
counts, complete compaction lists and index sums must match exactly.

The existing CUDA executable was attempted without rebuilding/modifying it.
It emitted invalid counts and FAIL on this host; nvcc, libcuda.so.1 and NVIDIA
device nodes were unavailable. It is not a usable numerical oracle here.
The repository verifier cleans/rebuilds existing CUDA, so it was not invoked
under the user-required read-only reference scope. Actual GPU cross-comparison
remains a checkpoint for a CUDA-capable host.
