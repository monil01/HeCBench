# Serial scatterThrust reference

Original workload10000000 100 for INT8,INT16,INT32,INT64,FP32,FP64:
600total physical indexed-store invocations per full native build. Each
call's raw output-byte clear remains OUTSIDE its timed interval. No warmup.
The source's six host/device-emulated buffers, full index/source input copies
and final output copy remain. Index arrays are actual int64 n-1-i; each typed
source value is i. Per-type srand123 calls remain although no RNG is drawn.

The opaque Thrust scatter API is represented by plain typed indexed stores
out[index[i]]=src[i], in a separate TU/noLTO. Production reads the actual
copied index array; it is NOT replaced by a closed-form reversal or cached
mapping/result. No attempt is made to invent or claim Thrust GPU internal
algorithms, launch topology, stream synchronization or hardware timings.
One entry-counter increment is inside each kernel timer and is disclosed.
Timing labels explicitly identify the scalar Thrust-operation reference.

P1 signed8/16 (and custom large-index signed32) conversions use explicit
low-word modulo plus in-range signed decoding, choosing the given source
host's two's-complement narrowing convention rather than implementation-
defined out-of-range signed C++17 casts. Widths are unchanged, as are the
source FP32/FP64 casts and exact native comparison. No wider production
precision, numerical tolerance, SIMD, concurrency or authored templates.
Positive CLI/byte-size bounds and allocation/I/O/nonzero failure guards
define invalid cases. Every original default input remains supported.

Original source-native predicate checks every typed output against
scalar_t(n-1-i). Independent validation proves all actual index-map bounds,
injection/surjection, exact typed source modulo words and FP32/FP64 integer
IEEE nearest-even conversion, inverse-coordinate output transport and known
reverse mathematical outputs. The production kernel is never called to
generate expected fields. Fixtures use identity/rotation/reverse permutations,
canaries, all6types and integer/signed-wrap/IEEE rounding boundaries.
Default10m values are exactly representable even inFP32; no assertion of
universal integer exactness beyond its binary32 range is made.

make all accuracy; make run. Standalone CMake targets scatterThrust-serial
and scatterThrust-accuracy. accuracy runs fixtures; --standard FILE requires
the original10m100; --capture FILE accepts bounded actual data. ASan+UBSan can
compile main/kernel/source_cpu or accuracy/kernel/source_cpu.

SCATTER_CAPTURE exclusively writes a host-endian raw frame: four uint64 fields
(magic,n,repeat,6); per type four uint64 fields (tag,width,actualcalls,success),
then ALL actual host int64 map, actual typed source, actual typed output.
Original frame1020000224bytes, allsix maps retained, no sampled/regenerated
capture. Host/device copies are whole-byte compared so their actual identical
fields are represented by the saved host fields only after complete equality.
No CPU expected field is synthesized as actual evidence. SCATTER_COMPARE
compares every regenerated actual frame byte after computation in another
native run without another large capture; evidence never feeds production.
Only final per-type states are captured, not100 intermediate snapshots.
SCATTER_TEST_CORRUPT is a diagnostic native-failure hook only. Raw frames
require matching integer/IEEE/endian representations. No GPU run is claimed.
