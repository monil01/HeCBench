# Serial assertion benchmark

The CUDA test launches 64 logical threads with N=60 and succeeds only when
device synchronization reports an assertion error. The serial test visits
the same launch domain and reports its first failed predicate through a C++
exception caught by the host test. This models a recoverable launch failure;
it does not emulate GPU diagnostics, parallel failure order, or device state.
The first failing serial lane is 60. Lanes 61–63 are also outside the valid
domain, but are not executed after that exception.

Both timed performance kernels retain their original assertions, dimensions
and loops. No floating point numerical output exists beyond timing. Exact
integer launch predicates and assertion counts are the correctness contract.
