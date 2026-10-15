# Scan3 serial: scalar library-semantic reference (P1)

`make && make run` executes original CUDA Make arguments `1000 33554432`:
one untimed warmup plus 1000 timed Thrust-semantic exclusive scans, followed
by 1000 timed CUB-semantic query/allocate/scan/publish/free cycles. Nothing is
cached or capped. Both paths use initial `0.f` and canonical ascending FP32
addition. Production `scan.cpp` never calls the CPU verification function.

The checked-in CUDA source contains **two opaque library paths**, not three
authored scan kernels. Root explicitly authorized straightforward scalar
equivalents under runbook4.2. No vendor lane/barrier/addition order, device
temporary-storage byte count, GPU performance or GPU bit parity is claimed.
The separate CUB adapter queries its actual host workspace size (one float
per element), allocates each call, computes every exclusive prefix in that
workspace, publishes all values to the output, then frees it. All those
operations are included in its real timing, including the extra CPU copy.
The host workspace is an implementation of this adapter, not a claim about
CUB's internal allocation. No invented vendor algorithm or third stage.

Input is source `fillRandom<float>`: `srand(123)` followed by one `rand()` per
element, double `256*rand()/(RAND_MAX+1.0)` then FP32 rounding. On the tested
glibc host, `RAND_MAX=2147483647`; rounded floats can reach 256. Positive
lengths use the unchanged source rounding helper. Its sizeof(int)=4 loop
propagates shifts1,2,4,8 but omits16: e.g.65537 becomes131071 and33554433
becomes67107841, not powers of two. This source quirk is preserved and tested;
the original33554432 standard is already a power of two and unaffected.
Zero, malformed, negative and unsafe source-overflow dimensions are rejected.
Safe source byte-count domain is helper-rounded length <=2^29. No external
input data is needed.

Original CPU verification, comparison and FP32 relative-L2 reduction remain:
skip index0, squared error and squared **actual output** accumulation in
ascending FP32 order (actual output is the original compare's first argument),
square roots, threshold **0.001f**. Zero-reference norm still fails (including
length1), and native FAIL now exits nonzero instead of the old unconditional
success. These verdicts establish source agreement, not ideal-sum accuracy.
Source FP32 overflow/cancellation and accumulated rounding are not repaired
with wider production arithmetic. Long-double/exact-dyadic diagnostics
quantify their gap separately; no tolerance is widened.

`make check && ./check` tests both real adapters against the literal CUDA CPU
reference and genuinely independent prefix/partition/impulse identities,
rounding bounds, cancellation/overflow, boundary lengths, and actual CUB
workspace/query/allocate/free receipts. Test-only `source_cpu.cpp` includes
the unchanged `../scan2-cuda/scan.h` helper; new production templates, SIMD,
threads or accelerator runtimes are not introduced. Independent glibc RNG
recurrence and integer nearest-even projection validate generated inputs.
Standalone CMake builds `scan3-serial` and `scan3-serial-check`.

Optional `SCAN3_CAPTURE=new-file` and `SCAN3_PROGRESS=new-log` enable exhaustive
validation. Capture contains the entire actual input and native CPU output;
each of the 2001 actual output arrays is losslessly represented by a complete
new array or an unchanged-array record after full-byte comparison. Every
actual call is also compared with the whole native source array. No output
sampling and no production result reuse. All observer I/O/comparison time is
excluded from compute timing; real production/workspace work is included.
Expected standard capture is 402,813,368 bytes, below the 2GB guard.

`./check --standard capture` regenerates **all** source-helper RNG inputs and
checks every actual input independently, computes all source CPU outputs,
decodes every call and compares every output, checks physical work receipts
(2001 scans, 1000 participating allocations/frees), and validates all prefix
rounding residuals. For source inputs, `input*2^23` is an integer; uint64
prefix sums and >=64-bit-mantissa long double give exact ideal-prefix math
throughout the original shape. Reported ideal absolute/max-relative/L2 gaps
are diagnostics, not falsely described as GPU or exact-prefix agreement.
On the original full standard all source/actual values matched exactly;
independent ideal-prefix relative L2 error was4.5795046575e-5, maximum pointwise
relative error1.13954114467e-4, maximum absolute error250585.487448. These
diagnostics normalize against exact ideal prefixes, unlike the native
source-vs-output comparison; they do not assert exact ideal-sum results.
