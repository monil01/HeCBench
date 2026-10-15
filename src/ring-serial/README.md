# Serial ring copy reference

Original recipe: `./main 1 67108864 100`. All14 lengths1,4,...,67108864 are
visited, each with100 complete directed ring sweeps. Original loop order is
preserved: copy slot0 into slot1, then slot1 into slot2, continuing around to
slot0. This propagates the initial slot0 values, not a simultaneous rotation.
Each size allocates its slots once, initializes the host with integer iota,
copies it into slot0 and zeroes the host, executes the full timed exchange,
then returns slot0 to the host and performs the original exact validation.
The inherited per-repeat vector allocation/swap was not the source operation.

The previous one-CPU-device default and warning are retained. `RING_DEVICES=2`
(1..8 supported) selects additional logical CPU storage slots, representing the
original hardware-dependent device count without creating threads/devices.
Default single-slot exchange has identical source/destination. We explicitly
define it as alias-safe memmove; this is a P1 CPU projection, NOT a claim about
CUDA's return status or overlap behavior. [CUDA memcpy documentation](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__MEMORY.html)
does not promise overlapping copies. The source ignores copy return codes and
warns on a single device. Multi-slot buffers are distinct. No literal GPU API
status, hardware concurrency, interconnect bandwidth or GPU timings are claimed.

The standard-library copy is opaque in a separate no-LTO translation unit;
every requested copy call and byte argument is counted. Counter overhead lies
inside timing. A one-slot call need not physically move bytes; byte arguments
are NOT claimed measured memory traffic. Neither source nor CPU projection
performs a reduction or arithmetic transformation of the input data.
Other logical slots are safely zero-initialized before first use, an unobservable
projection of source uninitialized allocation: ascending copy order writes
each slot before any first read. Inputs/index/length/counter ranges are checked.

`make`, `make run`, `make check` require only host C++17. Standalone/parent
CMake provide ring-serial/ring-accuracy. There are no authored templates, SIMD
intrinsics, threads, output caches or collapsed exchange repetitions. Normal
standard-library memcpy/memmove internals are opaque, not hand-coded intrinsics.

`RING_CAPTURE=/absolute/new/file` saves actual initial host words at each size;
an observer-only snapshot never feeds production. After the exchange every
actual final device buffer and returned host buffer is FULLY bit-compared with
that actual initial field before encoding them as aliases. Thus the artifact
represents all those fields without repeating identical bytes. For a run with
D slots, each case has D+2 actual field views of its stored array (initial host,
D final slots, returned host). Exact copies and observer matches are reported
in COPY_LEDGER records, bound to the actual command/slot count by private
receipts. This is not a capture of every intermediate copy or uninitialized
device state. The host-zero intermediate is fully checked, not serialized.

`RING_COMPARE=/absolute/existing/file` repeats all production work and FULLY
compares each actual field to the same artifact; it never supplies inputs to
production. RING_CAPTURE and RING_COMPARE are mutually exclusive, lossless,
native-endian int32. Budget<=500MB; original stored arrays total357913940 bytes
plus small headers. `./accuracy file` streams every integer, verifies all14
source lengths, and independently simulates provenance for all1..8 slot graphs.
Bounded signed asymmetric data fixtures replay a separate source CPU
element-copy sequence and check every intermediate word/guard. Default1 and
multi-slot2 original workloads are checked under Make and CMake, sanitizers
cover bounded kernels and whole actual artifacts, not all original100 sweeps.

Modified2026-10-15 from read-only CUDA source; original author Thomas Applencourt.
Repository BSD license retained. Private run/freeze/actual-data evidence is under
`.porting-state/porting_logs/ring-serial`; no generated expected arrays are
misrepresented as captured actual data.
