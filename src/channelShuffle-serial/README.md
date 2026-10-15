# channelShuffle serial

Plain host C++17 translation of the complete `channelShuffle-omp/main.cpp`
loops, cross-audited against `channelShuffle-cuda/main.cu`. The owned
`reference.cpp` is the literal float specialization of CUDA `reference.h`,
removing only templates/pragmas and marking unused parameters. Original
PyTorch/Caffe2 license is copied verbatim in LICENSE. No sibling source
includes, OpenMP headers, GPU toolchain, authored SIMD, templates or concurrency.
GPU execution is unavailable; source audit is not a GPU-match claim.

`make run` executes **2 224 224 100**, all N=1,4,16,64 by C=32,128,512.
For each shape the unchanged order is NHWC production100, NHWC source CPU100,
whole-array byte comparison, NCHW production100, NCHW source CPU1, whole-array
byte comparison. Timers surround only the production repeat loop. CPU reference
does not overwrite time. No warmup or RNG exists. Each call traverses every
element even when equal-valued input plateaus make repeated output identical.
Separate production TUs/no LTO and recorded reference disassembly protect/check
physical repetitions. Compiler auto-vectorization is not authored SIMD.

G groups reshapes each channel axis into (G,K=C/G), swaps these two axes, then
flattens. Layouts are distinct: NHWC strides by C; NCHW by H*W. The original
float initialization is `float(i)/numel`, **not** double division or i/numel
as exact reals: both integer arguments convert to FP32 before division, with
plateaus beyond 2^24. Validation remains exact memcmp (no floating tolerance).
Independent accuracy uses forward/inverse group coordinates and integer-only
IEEE binary32 nearest-even conversion and rational-division rounding, not a
second invocation of production as the oracle. Controlled unique index fields
avoid input plateaus hiding incorrect permutations; NaN payloads are transported
bit-exactly. No arithmetic reductions, atomics, or RNG are present.

Safety P1: positive strict CLI, groups dividing every C, int-safe original
index space, checked allocations and evidence I/O; invalid inputs return1,
source mismatch returns2 with FAIL instead of original unchecked success.
Original valid input/arithmetic/work/timing labels are unchanged. The previous
serial reduced Make args and omitted repeated NHWC reference work, now restored.

## Optional lossless evidence

Modes `CHANNEL_SHUFFLE_FORECAST=1`, `CHANNEL_SHUFFLE_CAPTURE=path` (exclusive
creation), or `CHANNEL_SHUFFLE_COMPARE=path` are mutually exclusive. Evidence
I/O is outside all original timed loops and never supplies computation inputs.
It can change cache state, so instrumented timings are not accelerator-comparable.
Forecast executes actual arrays and encodes/counts them without creating a file.
Each of 12 shapes records actual initialized input, actual final NHWC output,
actual final NCHW output; corresponding source CPU outputs are deduplicated
only after every actual byte compares equal. There is no claimed per-repeat
intermediate history, sampling, or regeneration of expected bytes as capture.

Full-shape one-repeat forecast measured **3,137,491,752 bytes** for all
**8,598,159,360 actual float words**, versus 34,392,637,440 raw bytes.
One full-shape one-repeat fixture snapshot is independently decoded/verified
before long standards. Its header records repeat1 honestly. Both original
100-repeat Make and CMake still do all source work, byte-compare every actual
final field against this same immutable snapshot, and create no second copy.
Successful fixture/accuracy is **not** a full100 native PASS: both real exits
and all actual field comparisons are required. Only the evidence repeat count
may differ; all shape/group/layout fields and every actual word must match.

Wire format (local native-endian uint32 words, documented not interchange data):
16-byte header: magic 0x43534846, version1, captured physical repeat, 36 fields.
Each field: seven uint32 N,C,W,H,G,kind(0=input,1=NHWC,2=NCHW),wordcount.
Blocks contain <=128 consecutive **actual** words. Two-byte mode,width header;
mode0 stores raw words (width32); mode1/2 stores that many raw seed words and
bit-packed zigzag modulo-2^32 differences from the previous same-lane word.
Encoder chooses smallest complete size including seeds; ties may stay raw.
Bits are packed low-bit first; zero width is legal. Signed zero, arbitrary NaN
payloads and all finite words are lossless. Every block has raw fallback.
No expected indices or procedural field formulas appear in the codec.
Decoder validates headers/length/EOF and full output equality. Capture hard
ceiling is5.9GB, reserving remaining agreed6GB for owned logs/builds/fixtures;
measured total is below preferred4GB. No other artifacts are deleted.

Build: `make`, `make accuracy`, `./accuracy`; standalone CMake also supported.
`./accuracy actual.capture` decodes every captured word, checks source CPU output,
inverse-coordinate identity and the independent software FP32 bit oracle.
Private checkpoint/manifest contain actual commands, exits, hashes and limitations.
