# FACE plain-host repair

make builds main-cpu and main with g++. make run retains BOTH original commands:

    ./main-cpu ../face-cuda/Face.pgm ../face-cuda/info.txt ../face-cuda/class.txt Output-cpu.pgm
    ./main ../face-cuda/Face.pgm ../face-cuda/info.txt ../face-cuda/class.txt Output-gpu.pgm

Standalone CMake builds the same two targets. Run from this directory. Only an
exact absent original input path falls back to this directory's ignored
data/Face.pgm, data/info.txt or data/class.txt. Arbitrary missing paths fail.
Output-gpu.pgm is the historical source filename, not a claim of GPU execution.

Data is the complete primary DVC object from src/face-cuda/dataset.tar.gz.dvc:
MD5 af9ec9c3cc1d8ca853a1fe37a193a1d2, 749172 bytes, configured remote
https://hecbench-geekdude.s3.amazonaws.com/files/md5/af/9ec9c3cc1d8ca853a1fe37a193a1d2
Recover only into owned ignored data/, verify MD5, extract exactly Face.pgm,
info.txt and class.txt. No reference/nonserial directories need to be written.
SHA256:

    Face.pgm  310dfa973611c8306e04f25bfaffee878392c6fc0ccb51901a31d209ecb8c97c
    info.txt  18ee8de141d50b1213a741fad92966a62e43e3807ff400a5ac5761f01159fac4
    class.txt 401b0614f367ffdecf42d9694ec80faf2279379719089eeabba9ac999c9f6d26

The full 1280x626 image, 25 stages, 2913 weak classifiers, scaleFactor1.2f,
minNeighbors1, GROUP_EPS0.4f, source 24x24 window and all18 pyramid scales
remain. There are no RNG draws, warmups or repetition arguments in this source.
All native work is retained: image downsampling, integral/squared integral,
rectangle-corner preparation, every stride1 window, per-stage early rejection,
grouping and original asymmetric box raster. The original OMP/CUDA code offloads
only rectangle-corner preparation, NOT the host cascade. main retains its full
gid0..2912 loop as plain host SERIAL_PREPARE; main-cpu retains the source nested
CPU preparation branch. Neither calls an expected/oracle implementation.

Full original-image diagnostics exposed signed overflow in the source's int
integrals/Haar arithmetic. Production now uses explicit uint32 modular operations
and bit-preserving signed32 results; accumulators remain int32, not double/int64.
This defines the observed source two's-complement behavior and yields exact
genuine original CPU detections/pixels. No tolerance or threshold is changed.
Unsigned variance, integer square root, double0.4 stage threshold, FP32 scale/
grouping arithmetic and source integral-buffer tails across scales are retained.
Source non-bordered prefixes/23x23 normalization-corner differences are NOT
silently replaced by a different textbook Haar detector.

Missing helper chain/dual linking is restored locally. Bounded image/model/CLI
readers reject malformed/truncated/overflow/invalid-shape/geometry data. Failed
output returns nonzero without claiming image saved. Out-of-image drawn pixels
are safely clipped; all standard pixels remain source-exact.

Private evidence under .porting-state/porting_logs/face-serial checks genuine
read-only source CPU 341 raw candidates/29 grouped faces and exact output bytes.
Independent math checks all2370198 windows/36058268 weak evaluations, all629208
prepared corners (including last97 logical nodes), every integral/pyramid pixel,
retained tails, graph-component grouping and all801280 output pixels per image.
Known Haar branches/wrap/sqrt/integral/grouping/border fixtures, both complete
native/CMake/SAN paths and19error guards passed. Original native code has no
PASS/self-verifier; successful completion is independently checked, not relabeled
as a fake native PASS. GPU runtime unavailable: read-only source audit only.
