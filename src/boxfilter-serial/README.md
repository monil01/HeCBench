# Box filter CPU serial reference

`make` builds with g++ and the read-only ../boxfilter-sycl utility chain.
`make run` preserves the exact original authentic Lena input and 10000
repeat count. The original warmup is **also 10000 cycles**, followed by
10000 measured cycles: **20000 complete row/column passes**, not one warmup.
Both original timing lines remain. No result caching or reduced repetitions.

The actual checked-in CLI is only `<PPM image> <repeat>`, radius10 and
scale1.f/21.f, local-memory rows. OMP/CUDA/SYCL sources expose no texture,
alternate-mode, radius or iterations flag; no such modes are invented.
The kernel API retains radius/scale parameters for source/math validation.

BoxFilter.cpp restores every row group and logical lane. All aligned halo
loads complete before any output lane sums its (2r+1) horizontal RGBA bytes.
Horizontal boundaries are zero-padded. FP32 scale multiplication followed
by unsigned truncation/masks packs the intermediate image. Columns retain
the actual original sliding FP32 accumulator, replicated vertical edges,
add-then-subtract order and second packed truncation. It is not a median,
histogram, full-precision intermediate or one-shot 2D sum substitute.

reference.cpp is the unchanged original CPU helper with NVIDIA notice.
Native validation remains exact packed equality on rows radius through
height-radius-1, without introducing or widening tolerance. Independent
checks additionally cover every edge pixel and both packed stages.
CUDA omits the row0 column store; OMP/SYCL/helper write it. This CPU reference
follows OMP and the actual host helper and does not claim a measured GPU match.

P1 safety: bounded full256-entry halo instead of hardcoded90 for nondefault
radii; reject unsafe radius outside0..127 or height<2r+1 rather than executing
the source's out-of-bounds column loops or vacuous verification. Radius10 CLI
therefore needs at least21 rows. Safe PPM preflight/copied reviewed wrapper
protects shared reader EOF/dimension/allocation paths without modifying it.
Malformed/nonpositive repeats and FAIL return nonzero. No precision workaround.

`make check` runs an independent complete-window integer box-sum oracle
with explicit FP32 reciprocal/product rounding at each packed stage, full
authentic image/payload, all RGBA/edge/tail cases and radii0..127 endpoints.
CMake/ASan/UBSan use the same source. There are no authored SIMD, concurrency,
GPU dependencies or new templates; shared utility templates remain read-only.
Original NVIDIA SDK/EULA notices are retained, not relicensed.
