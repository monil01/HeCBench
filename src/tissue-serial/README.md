# Tissue serial reference

`make run` restores the original `32 100`, not `8 2`. The exact original
OpenMP numerical body is in a separate translation unit. It retains two
production warmups, two original CPU-reference calls, and 100 timed physical
calls, with no LTO, cached output, generic matrix multiply, reassociation,
new templates, authored SIMD or threads. A standard call evaluates all
32,768² source/previous-level pair contributions; 100 timed calls retain
107,374,182,400 pair visits.

The operator is linear accumulation using random lookup tables indexed by
Manhattan distance and a species offset. Dimension controls point count,
not a regular coordinate mesh. Original random coordinates and full maximum
arrays are preserved, including unused species/table/tail values. Coordinates
use `nnt` stride even for smaller dimensions, not `nntDev`. All 294,912 implicit
seed-1 libc RNG draws and their original FP32 conversions remain. No tissue
physiology, diffusion PDE or empirical biological accuracy is inferred from
these random benchmark inputs.

Each point uses four strided FP32 partial sums, then ascending partial 0
assignment and partials 1–3 addition. This canonical serial/source-CPU order
does not reproduce an arbitrary race of the original OMP/CUDA parallel writes.
The original OMP absolute threshold `0.1` is unchanged (CUDA uses `0.01` for
its source-to-source check). Both native source arrays match exactly here;
independent higher-precision errors use the selected original OMP threshold.
Finite guards now reject NaN-blind success, invalid dimensions/repeats and
allocation/evidence failures return nonzero, and successful stdout is unchanged.

Independent accuracy derives the complete linear operator with reverse-order,
separately accumulated long-double previous/source terms, not the production
four-partial fold. Every pair of every actual point is evaluated; all source
CPU, warmup and final arrays and all original RNG/input bits are checked.
Controlled constants, impulses, species/index layouts, partial widths 1/2/4/8,
tails, canaries, repeats, integer FP32 rounding and known libc words provide
additional fixtures. Full-size one-call preparation checks 1,073,741,824
independent pairs, max absolute discrepancy 0.042334 < unchanged 0.1; this
preparation alone is not the original 100-call standard. Private checkpoints
record actual full-run exits.

`TISSUE_STATE_FILE=path` writes a new final capture, or byte-compares every
newly computed field with an existing capture, never overwriting or supplying
data to production. It captures all eight full arrays (coordinates, two
tables, final/previous/strength/source-CPU/warm outputs), 1,572,928 bytes
including the 64-byte header. Warm copy and evidence I/O are outside timing.
CMake executes all original calls and compares every captured byte without
another file. Only warm/final states are stored, not every timed repetition.
Full sanitizer artifact validation is not a full 100-call sanitized-production
claim. Original source and TWS September 2014 attribution are retained;
no new license grant, GPU execution/performance parity or physics claim.
