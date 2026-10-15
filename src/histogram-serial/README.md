# Serial Histogram

`make && make run` preserves the original `./main --i=100`: generated
1920x1080 RGBA input, entropy0, no external data. The source initializes
MT19937 with {0x123,0x234,0x345,0x456}; four draws per pixel, including unused
alpha. Source RandomBits actually takes the LOW byte of each generated word,
despite an inherited comment about a second-order byte. RNG/helper files are
unchanged. No authored templates, SIMD, threads, offload or cached results.

## Actual source contract

The three active genres are uchar1 average RGB, uchar4 RGB (alpha ignored), and
float4 RGB (all four input components converted byte/256 in FP32). Each genre
runs shared-memory and global-memory atomics: six active256-bin tests. Each
test physically executes one verification warmup plus100 timed calls,606
total calls.64 is a row stride, NOT another active source bin family. Existing
templates remain; a float64-bin specialization is tested only as a fixture.
No64-bin uchar production family is invented: byte decoding ignores NUM_BINS
and would index out of range for bytes>=64.

Original TestGenres passes width,height into TestMethods's height,width
signature. This source argument swap is deliberately preserved: displayed
1920x1080 becomes actual kernel width1080,height1920. Every2073600pixel is
still covered, with the original reference using that same interpretation.
Metadata's3840x2160 override is distinct from original Make defaults and is
not silently substituted for the standard.

The already-working serial256-team*128-lane traversal is retained. All lane
clears finish before additions, and all shared additions finish before lane
publication. Each team gets1024 partial slots, only channel*bins entries live.
Shared counters retain source per-channel padding. Final uint32 reduction is
ascending group0..255. Each call allocates a fresh partial buffer, clears live
counters and overwrites every output. Unsigned increments/reductions are exact
integer operations; serialization of atomics does not change modular sums.
Default shapes cannot overflow counters. Host arrays replace mapped buffers;
there is no device transfer/runtime on a host-only implementation.

The source CPU HistogramGold, RGB averaging/integer division, FP32 byte/256
conversion, decoding, warmup and100-iteration timing loop remain literal.
Original native labels and real chrono timing are retained. As in OMP, timing
includes partial allocation/computation/free; optional capture I/O is excluded
by measuring those portions in two REAL chrono intervals. Milliseconds retain
the source float rounding before accumulation into the driver double. Source
hardcoded41GB/s peak is only an inherited reporting denominator, not measured
hardware bandwidth. Native warmup AND final timed result must compare exactly;
CUDA's failure assertion is restored where the OMP copy had disabled it.

## Build, checks, and complete actual-state evidence

Standalone CMake builds `histogram-serial` and `histogram-serial-check`, with no
OpenMP/CUDA runtime. Make no longer forces DEBUG. Explicit DEBUG dumps only
initialized live partials, not source padding with indeterminate contents.

`make check && ./check` tests source CPU reference and independently counts
frequencies, channel conservation, unique logical ownership, reset/tail guards,
all65536packed16-bit words,24/32-bit channel packing, every float bin boundary
and adjacent FP32 values, source MT known vectors, a separate circular-index MT
recurrence, and entropy -1 through4. Zero-size internal-kernel fixtures do not
change positive-only driver dimensions or constitute reduced standard runs.

TEST-ONLY source_cpu.cpp includes the ACTUAL original OMP driver/helpers
read-only in a namespace. Only CPU HistogramGold and generator are reachable;
unused offload wrappers/driver are removed by function-section garbage
collection. No OpenMP flags/runtime/functions are used by either final binary,
and this reference is NEVER production-linked.

`HISTOGRAM_DUMP=/new/owned/path ./main --i=100` optionally records ALL typed
inputs (including alpha), original native Gold, every live team/channel/bin
partial and every final output from ALL606actual calls, plus actual work
counters. Capture refuses an existing path. Expected standard capture is
415720928bytes, below0.4GiB. `./check capture.bin` checks the complete artifact:
actual converted inputs against pristine source generation, all input RNG
bytes against independent recurrence, actual bins against pristine CPU Gold,
independent row-major frequencies and team ownership, and every call's reset,
clear/publication/reduction work. There is no output sampling and no second
production call used as the independent oracle. CMake and SAN checkers can
scan that SAME optimized native artifact without duplicating the benchmark.

## CLI, optional files, and honest limitations

Valid source flags/defaults and report order are preserved. Invalid numeric
arguments, nonpositive work, invalid entropy, or source signed-index/RNG-count
overflow fail explicitly (exit2), not reduced work. Missing/invalid TGA retains
exit255. Valid TGA16/24/32-bit raw/RLE pixel formulas/order are retained; truncated
headers/runs and nonpositive dimensions are rejected, ID lengths use unsigned
bytes, and reused image buffers resize safely. These are input-safety repairs,
not changed default algorithm/precision. Source colormap handling skips its
legacy length expression rather than interpreting a palette; no general TGA
codec correctness is claimed. Generated standard uses no TGA file.

Optional `--report` preserves six entropy datasets followed by eight external
TGA names. Those external files are not checked in/authenticated here; report
diagnostics use explicitly labeled private fixtures, NOT synthetic replacements
for an asserted authentic standard. Original Make standard has no data download.

Source float kernels require finite samples in[0,1);1.0 decodes to bin256 and
negative/NaN/out-of-range casts or indices have source undefined behavior.
Driver-generated values are exact dyadic fractions within range. Generic
RandomBits out-of-range shifts and large signed RNG counters also have source
limits; tested source paths avoid them and driver overflow is rejected. Source
Gold's float-struct reinterpretation relies on the inherited contiguous layout
of this compiler/ABI. Current sizeof/layout and all actual source values are
checked, not a claim of arbitrary-ABI portability.

OMP flattened team assignment differs from CUDA32x4 geometry: partial layouts
need not match, but complete integer bins do. CUDA shared accumulator's `>`
guard is inactive for the aligned256/768-bin standard; unaligned64-bin
specializations could expose its source out-of-bounds defect, so no CUDA
equivalence is claimed for that diagnostic. GPU unavailable: read-only CUDA
source audit, NOT measured GPU parity. SAN covers bounded production paths and
full captured-artifact validation, not a duplicated sanitizer full100 benchmark.
Private receipts contain actual gate exits, provenance, hashes and limitations;
root reviews/stages/commits.
