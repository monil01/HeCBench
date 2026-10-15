# Serial unfold backward reference

Original Make workload: 10000000 1000. The actual source specializes int,
64 logical lanes, four guarded slots per lane, 256 elements per logical block.
The serial loop preserves block/lane/slot traversal, increment-inside-valid
guard and original left/right fold arithmetic. No authored templates or
generic replacement of its production loop. Own translation unit/no LTO
preserves every physical call; one entry counter increment is inside timing.
Input seed123/rand()%256, two arrays, output initially zero, cumulative +=
across all1000calls remain. There is no per-call output reset or warmup.

Default idx_dim0,size2,step1,strides1 mathematically selects exactly fold0,
so its incidence operator is identity and final exact output is repeat*input.
That identity is the independent oracle, NOT a production shortcut. This
source benchmark is not a complete arbitrary-tensor PyTorch unfold wrapper.
Generic bounded fixtures enumerate all candidate fold incidences independently,
test offsets/strides/empty intersections/cumulative7calls/signed data/canaries,
and preserve the source's exact pointer-offset meaning.

The original CPU exact-equality predicate is separately owned. Whole actual
input/output checks also use independent 31-word glibc RNG and int64 truth,
no tolerance or floating arithmetic. Reproducibility is for this glibc host,
not every C library. Strict positive CLI/index bounds and an actual maximum-
input-dependent repeat bound reject signed-int overflow before computation;
there is no needless fixed repeat cap. The original10m1000 always fits int32.
No undefined signed-overflow/GPU-parity claim is made.

make all accuracy; make run; ./accuracy for fixtures.
Standalone CMake builds unfold-serial/unfold-accuracy. Compile main/kernel/
source_cpu or accuracy/kernel/source_cpu with ASan+UBSan for sanitizer checks.
UNFOLD_CAPTURE creates an exclusive host-endian frame: four uint64 fields
(magic, n, repeat, actualcallcount), all actual int32 inputs, all actual final
int32 outputs. Original frame80000032bytes; no regenerated/sampled capture,
and evidence never feeds production. accuracy --standard FILE verifies all
data/source predicate/RNG/independent math; --capture accepts bounded frames.
Only final accumulated state is captured, not each repetition intermediate.
UNFOLD_COMPARE reads an existing frame and compares every actual header/input/
output byte after a second native run without creating another large capture.
UNFOLD_FAIL_ALLOC=1/2 and UNFOLD_TEST_CORRUPT are diagnostic fault hooks.
SourceCPU/capture/validation are outside the original chrono timed loop.
No precision/tolerance/work reduction, cache, SIMD, concurrency, GPU timing,
or actual accelerator cross-run is claimed. Original BSD-style license retained.
