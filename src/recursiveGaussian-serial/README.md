# recursiveGaussian serial

Build with make or standalone CMake using g++. make run preserves the original
StoneRGB.ppm image and 1000 cycles, preceded by the original single warmup.
Sigma is 10, order is 0. Each call performs both FP32 forward/backward column
filters and both tiled transposes. No products, phases or cycles are cached.

The OMP lane-zero stub was removed. Every tile's 256 loads precede its stores;
each recursive column starts from its own input/output base, with boundary
states and intermediate packed-byte truncations retained. Source CPU negative
clamping is used before unsigned conversion (CUDA/OMP omit that guard).
Coefficients come from the unchanged read-only source host helper.
FP32 contraction is disabled; no double production recurrence is substituted.

The tracked original image is 1920x1080, 6220840 bytes:
SHA256 677de1e363dc919897befecff8456830c46e9ec55c873220a28d3bc38e8d2235;
Git blob c6a93bca594a5b9e7dba5e64913b3e011bf3d624.
No synthetic or downloaded standard input is needed.

CLI: ./main image.ppm positive_cycles. P6 RGB is padded with zero alpha just as
the original helper. Invalid/missing/truncated/oversize images and invalid
cycle counts fail nonzero. The bounded reader avoids the original shared
reader's truncated-header loop and allocation-error hazards.

Native verification still uses unchanged shrCompareuit with epsilon 1.0 and
threshold 0.01. This helper compares FP32-converted packed unsigned words,
diff strictly less than 1.0, and mismatch count strictly below 1% (not a byte
tolerance). Native mismatch now exits 1 rather than printing failure/exit0.
Output identifies Serial versus source CPU; the historical function name
GPUGaussianFilterRGBA remains for the original timed four-stage entry point.

Private evidence in .porting-state/porting_logs/recursiveGaussian-serial covers
exact source CPU and independent channel/axis difference equations, full
authentic image, analytic coefficient and repeated-pole impulse identities,
finite boundary states, tile edges, clamp/truncation/masks, reader equivalence,
native threshold, Make/CMake, malformed input and ASAN/UBSAN.
GPU execution is unavailable. CUDA/OMP comparison is read-only source audit,
not a claim of GPU numerical equivalence or GPU timing.
