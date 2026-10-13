bm3d serial reference
=====================

Build with `make` using host g++ and libpng. Computation is scalar C++ with
no CUDA/OpenMP/concurrency. The existing checked-in CImg helper is used for
image formats, exact byte color conversions and PSNR, with display disabled
and direct libpng enabled. No external image conversion program is needed
for the standard PNGs. Its existing header emits compiler warnings; it is
read-only reference material and has not been modified.

`make run` preserves the original standard exactly:

    ./main noised-bufferfly-20.png denoised.png 20 color bufferfly.png

This performs 100 complete repetitions. `make smoke` uses a separate executable
compiled for one repetition on the same original image, writing smoke.png.
`make check` runs an independent mathematical oracle. `make check-full` runs
full-size original-image mathematical recomputation and strict output comparison.
`make fixtures` runs
only separate synthetic analytical/small-image checks. fixture.pgm is an
explicit constant 8x8 grayscale CLI fixture, never a standard-data replacement.

The original inputs are checked-in files, not DVC downloads. Copies in this
directory are byte-identical and ignored generated data. If absent, copy only
these two files from ../bm3d-cuda/ before running. SHA256:

- bufferfly.png: e6b589bb9162543342478a16a3acc2c258a0467cb844401f17d6306d50574abe
- noised-bufferfly-20.png: d33cfa84daf3e81b19cf8a9789eaecf45bd7be62631af949603741655c17cecc

Both PNGs are 1024x768 RGBA with every alpha byte 255. Direct libpng retains
alpha while the original no-libpng CImg loader converts PNG through PNM;
the compared RGB channels are selected explicitly for RGBA references. Gray
alpha references similarly select grayscale. Other reference channel/shape
mismatches still fail through the original CImg PSNR contract.

Every invoked source stage is translated: squared-distance block matching,
ordered packed-coordinate selection, power-of-two group truncation, gathering,
8x8 forward DCT, stack-axis Walsh-Hadamard transform, hard thresholding,
inverse Walsh-Hadamard normalization and group weights, inverse DCT, Kaiser
weighted numerator/denominator aggregation, and rounded/clamped final division.
The original driver invokes only this hard-thresholding BM3D stage. No Wiener
second stage is called or implemented by the CUDA source.

Parameters remain n=19, k=8, maximum total group size=16 (Params stores N=15),
distance threshold=2500*64 with strict less-than, step=3, L3D=2.7f. Distances
shift right by 2 before packing with the signed-byte coordinate key. Grayscale
variance remains 625 regardless of sigma. Color variances use the original
float sigma squared truncated to long and integer YCbCr formulas; standard
variances are 131/118/132. Kaiser constants, DCT butterfly float expressions,
strict threshold comparisons and lrint ties-to-even are retained. Contraction
is disabled. GPU atomics become deterministic sequential float additions.

Matching preserves source clipping relative to each 32-reference rectangle,
including its asymmetric left-edge search. Reusing per-column SSD preserves
exact integer patch distances. Global top-15 selection is equivalent to merging
the source warp-local top-15 lists: an element outside a local top-15 cannot
enter the global top-15; packed keys totally order distinct displacements.
Reference placement/batches preserve right/bottom endpoint clamps. Only active
groups/populated layers are stored and transformed: unused uninitialized GPU
batch padding cannot contribute to any aggregation output. No live stage or
patch is skipped, and matching is recomputed on every repetition.

Workspace and image IO are outside timing. Steady-clock timing includes reset
of all aggregation buffers and all matching/filtering/aggregation computations
for every repetition. The timing label says serial rather than device. Sigma,
mode, channel variances, dimensions, saved image and optional PSNR are retained.
The source has no native PASS/FAIL or PSNR quality condition; the driver does
not fabricate one. It rejects invalid input, nonfinite/uncovered aggregation
and malformed sigma. Standalone oracle PASS means actual checks succeeded.

Source limitation: for widths with (width-7) divisible by 96, a final reference
rectangle can start at stacks_dim.x, then clamp its lane-zero reference one
pixel behind it. The CUDA unsigned inner_p_x underflows and indexes shared
memory out of bounds. This port explicitly rejects that undefined geometry
instead of fabricating equivalence. Default width 1024 is unaffected. A
reviewed reconstruction of the intended clamp for those widths is deferred.

Independent accuracy uses direct 8x8 SSD plus full candidate sort, orthonormal
double cosine matrices, explicit Hadamard sign matrices and double weighted
aggregation. Acceptance is abs(actual-expected) <= 1e-3*max(1,abs(expected));
integer matching lists/gathering are exact. Coverage includes 64 DCT impulse
bases, constants, all group powers, exact threshold boundaries, zero variance,
rounding/clamping, a complete 42-group/575-pixel small image, and 740 matched
groups from original-image rectangles spanning corners, interior and batch
boundaries. 147 original-image channel stacks are fully compared. This is
not a GPU cross-run claim.
All these checks and ASan/UBSan passed; maximum normalized error 9.96738673e-5.

Subsequent full-size validation covers all 86700 matched groups exactly and
260100 independently recomputed channel stacks. All 2359296 unrounded pixels
pass the unchanged 1e-3 rule; maximum normalized error is 3.43274427433e-6.
Strict rounded-output comparisons nevertheless fail at 66 YCbCr and 136 RGB
byte values where float/double results cross half-integer rounding boundaries.
Those failures remain visible; make check-full exits 1. Full double-oracle
PSNR 32.1254450071 agrees with standard 32.1254440373 within 1e-3. Production
precision/output are unchanged. This double-oracle byte mismatch is not waived.

Source-FP32 resolution: `make check-source-fp32` builds a separate private host
shim from literal original CUDA arithmetic bodies. It does not include or call
production bm3d.h/transforms.h. `audit_source_fp32.py` verifies literal source
provenance before execution. Direct SSD/full sort independently creates all
groups; source DCT/FWHT/threshold/gather/aggregation/final bodies are compiled
by host g++ with contraction disabled. CUDA context is scalar, and exact
unsigned reduction contributions are accumulated with source tid=0 scheduled
last, so its original weight assignment observes the complete count.

Every one of 2359296 standard RGB values agrees exactly with this source-FP32
golden, including all 136 historical double-oracle discrepancies. `make
compare-source-fp32` followed by `./compare-source-fp32` checks all 2359296 raw
values bit-for-bit and all YCbCr bytes exactly against separately generated
artifacts; zero mismatches. Golden PNG SHA256 is identical to standard output.
Private shim ASan/UBSan also passes. No tolerance or production precision was
changed. The cause is double-vs-original-FP32 arithmetic crossing rounding
boundaries; the double diagnostic retains its strict FAIL, while the
source-aligned FP32 golden establishes exact source-precision correctness.
This verifies canonical serial execution of source arithmetic, not actual GPU
scheduling/FMA. Source-FP32 artifacts are ignored generated files.

The standard completed all 100 repetitions: wall 471.60s, average compute
4.71286s, output PSNR 32.1254. Independent stdlib PNG CRC/deflate/filter decoding
and double PSNR calculation give 32.1254440373. One-repeat smoke and 100-repeat
standard PNGs are byte-identical, SHA256:
dd15e2a251653c231051c584bff5b6742f9d4d486d8a535df3d1df79e1934e43.
The exact supplied noisy input has PSNR 37.7597277944, higher than the result;
this quality regression is recorded honestly. An initially invented improvement
assertion was removed because the source has no such criterion; no numerical
tolerance or source self-check was weakened.

Existing CUDA was attempted read-only with exact inputs and output directed
here. It aborts before computation because its PNG loader needs unavailable
convert/gm; nvcc, libcuda.so.1 and NVIDIA devices are also absent. No valid GPU
numerical comparison is possible here. Existing CUDA outputs are not treated
as gold. Actual GPU comparison remains deferred to a CUDA-capable host with
working image IO; compare decoded output at the same 1e-3 rule and PSNR, and
investigate differences rather than weakening tolerance.
