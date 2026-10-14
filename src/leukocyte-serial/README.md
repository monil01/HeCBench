# LEUKOCYTE plain-host port

Build with `make` (g++ and libm), or standalone CMake. The full original
`make run` is `./main ../data/leukocyte/testfile.avi 100`: detection on frame0,
then tracking frames1..100 inclusive, all detected cells and all20 snaxels.
There are no warmups, skipped frames, threads, offload or authored SIMD.

The copied Meschach library builds entirely inside this port's `.build/`;
neither build system invokes a reference/shared library Makefile. This source
revision does not use GSL. Normal CPPFLAGS/CXXFLAGS/LDFLAGS/LDLIBS overrides work.
The original `meschach_lib` source/license files must accompany this port.

Authentic video: tracked `src/data/leukocyte/leukocyte.tar.bz.dvc`, primary DVC
object `https://hecbench-geekdude.s3.amazonaws.com/files/md5/79/470dcf4adeda242fec899bf0af6553`.
Verify archive MD5 `79470dcf4adeda242fec899bf0af6553` (113303206 bytes), extract
`testfile.avi` into ignored `data/`. Video SHA256:
`e3123dd9354293ab41703fc4f9e7c7cf8f7061e09b05d3ad9925941aa19020cc`.
Only when the exact original relative path is missing does the driver fall
back to owned `data/testfile.avi`; arbitrary missing inputs still fail.
The video is raw640x480 grayscale,600 frames, not the Heartwall video.

Production preserves source FP32 GICOV/MGVF and source double image/ellipse
math, original thresholds and convergence. All256 logical MGVF lanes and
all cells execute as read/compute, delayed-write, reduction and convergence
loop phases. The original FP32 reciprocal-to-row calculation aliases pixels
for some widths (authentic width61 at frame4); integer division repairs that
indexing bug without upgrading floating-point precision. Shared-memory reads
are explicitly completed before previous-block writes, defining the intended
Jacobi buffering equation where the GPU source has an ordering ambiguity.
No GPU numerical equivalence is claimed.

Native output is the original final `result.txt` cell-ID,x,y format and actual
stage/application timings; there is no source native PASS check. Successful
original100-frame Make/CMake/SAN outputs agree exactly with a separate CPU
Jacobi control. Complete stage traces, independent raw-AVI/gradient/GICOV/
dilation/ROI/normalization checks, geometry/contour fixtures, sanitizer/CLI
evidence, source exceptions and provenance are retained in
`.porting-state/porting_logs/leukocyte-serial/` for coordinator review.
CLI accepts a positive integer count smaller than the video's frame count;
malformed input/raw-frame bounds and output failures return failure.
Legacy unused AVI writer/audio paths are not a general codec/security rewrite.
