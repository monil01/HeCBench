# Serial dispatch: host timing surrogate

This benchmark's source kernel is EMPTY: there is no scientific numerical
kernel/output to validate. Accelerator versions measure enqueue/completion
overhead. A plain serial CPU cannot reproduce GPU enqueue, asynchronous queues
or device synchronization latency. This port measures ONLY actual synchronous
HOST empty-function calls and retains the three original timing labels for
tool compatibility. Do not interpret these numbers as GPU performance/parity.

Original workload is preserved:1100single calls for enqueue samples,1100single
calls for dispatch samples, then1100batches of1000calls =1102200physical calls.
The first100samples of EACHstage are excluded from mean/population standard
deviation; the next1000are converted from float milliseconds to microseconds
per call (divided by1000for the batch case). The float left-fold arithmetic and
sqrtf-equivalent result match the original OMP statistics. No tolerance or
precision change, fake computational kernel, async emulation, new templates,
threads/offload or SIMD intrinsics are introduced.

The inherited inline empty function let the compiler erase all actual calls.
Its separate translation unit/no LTO now preserves the calls. A test-only
counting linker wrapper uses the EXACT default main.o and confirms1102200real
calls. That instrumented executable is a correctness probe, NOT a performance
measurement; the production empty function has no added counter/state writes.
Actual callsites/loops are also captured from the unmodified default objects.

`make run` prints the original three timing lines, without an invented PASS.
`make check` validates8048statistics assertions: constant and alternating known
means/SDs, an exact one-outlier variance999, batch units, ignored infinite
warmup samples, source std::for_each bit agreement and independent long-double
population moments at the runbook default1e-3*max(1,abs(expected)). Numerical
accuracy here means STATISTICS accuracy only; the kernel itself has no values.

Optional `DISPATCH_STATE_DIR` writes three4432-byte records outside timed
intervals: all1100actual sample values, six-word stage/warmup/batch header and
the actual float mean/stddev. `./accuracy --check-dir DIR` verifies every sample,
actual output statistic/source bits/independent mean and variance, exact file
lengths and original sample memberships. Actual timings are nondeterministic
and are NOT compared for equality across models/runs.

Standalone host CMake replaces an unsupported MODELserial parent macro. The
original AMD MIT license is retained. Native has no input/RNG or required
arguments; source main(void) consumes none. Optional state I/O failures return
nonzero. CMake, ASAN/UBSAN/leaks, actual sample validators, invalid-batch and
corruption/I/O guards are checked; they are not GPU correctness tests.
