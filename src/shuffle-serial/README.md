# Scalar CUDA shuffle reference

Original Make workload200000 100. Broadcast has256 logical threads/eight
32-lane warps. XOR cases8/16/32 initialize lane&(subgroup-1), then each mask
reads the previous complete warp state before publishing any new register.
Pattern cases initialize every source register and broadcast actual lane0
of each warp (full32width even for8/16). No closed-form sum/result production.

Matrix has2^27 FP32 elements, not the old2^20. For blocks8/16/32 every valid
block lane loads its input register before the synchronous exchange and
store to reversed lane. This operation reverses within each block; it is not
a general matrix transpose despite the original label. The original five
host/device-emulated buffers and explicit full input/output copies remain.
Each of six broadcast cases executes200000 warmup AND200000 timed calls;
each of three matrix cases executes100 warmup AND100 timed calls. Source
CPU nested-loop reference runs after every matrix case. Native broadcast
exact equality and matrix abs1e-6 remain; nonfinite actual/failure statuses
and CLI/I/O errors are hardened. No source/precision/tolerance/work cut.

Separate kernel translation unit/noLTO retains physical calls. Entry counters
add one increment per kernel call inside timing; logical counts are not
hardware instruction/performance claims. Source-register arrays and publication
copies serialize warp exchange, not actual CPU concurrency/SIMD/accelerator
synchronization. Source pattern0xDEADBEEF's implementation-defined unsigned
to signed conversion is explicitly selected as int32 -559038737(P1). CUDA
hardware behavior for warp masks/unused block lanes/timings is not claimed.

Input is literal float(i)*10.0f, with its two binary32 rounding stages and
plateaus above2^24 retained. Independent integer IEEE nearest-even encoding
checks every saved input word. Independent XOR low-bit involution implements
the mathematical group reversal; full sourceCPU+integer-bijection/output-bit
checks cover all saved fields. Fixtures include arbitrary IEEE payload copies,
canaries, subgroup algebra and initialization rounding boundaries.
make all accuracy; make run. Standalone CMake targets shuffle-serial and
shuffle-accuracy; accuracy fixtures; accuracy --standard FILE or --capture FILE.
ASan+UBSan can build either main/kernel/source_cpu or accuracy/kernel/source_cpu.

SHUFFLE_CAPTURE exclusively creates a host-endian frame: four uint64 fields
(magic,total,broadcast-repeat,matrix-repeat); six records (subgroup,patternflag,
actualcallcount uint64 plus256 actual int32 outputs); entire actual device
input; three records (subgroup,actualcallcount,CPU-bit-equality uint64 plus
entire actual output). Original frame2147490040B. Each actual CPU field is
represented by its corresponding actual output ONLY after full byte comparison,
never expected regeneration/sampling. SHUFFLE_COMPARE compares every actual
header/input/output byte to the same saved frame after a second native run;
it never feeds production. Final per-case states only, not every repeat snapshot.
Evidence I/O/allocation/source verification/copies stay outside kernel clocks.

SHUFFLE_TEST_TOTAL (positive multiple32, <=2^27) is a bounded-test-only override;
default always has the original full shape. SHUFFLE_TEST_NAN and
SHUFFLE_TEST_CORRUPT_BCAST are explicit native failure-test hooks.
The full-standard validator rejects bounded shapes or shortened repeat counts.
Int64 warm+repeat loop bounds avoid original int addition overflow without an
unnecessary repeat cap. No GPU, every-intermediate or full-standard sanitizer
production claim unless separately recorded. Original embedded AMD MIT retained.
