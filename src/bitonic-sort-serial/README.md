# Serial Bitonic Sort

`make run` retains the original `./main 25 2`: exponent 25 (33,554,432
int32 elements), random seed 2. The second argument is NOT a repetition
count. Exponents 0 through 29 and signed int seeds are accepted.

The original OpenMP step/stage/coordinate sorting-network body is retained
in `kernel.cpp`, without offload pragmas. It runs once (325 stages at the
standard size), followed by the original complete CPU `BitonicSort`
reference. These are comparison networks, not production library or
counting sorts. The standalone host Make and CMake builds need no GPU or
OpenMP runtime. The kernel is a separate translation unit; do not enable
link-time optimization when measuring all original work.

Initialization, `srand(seed)` / `rand()%1000`, ascending integer ordering,
timed region and native PASS/FAIL labels are unchanged. Added strict
argument/geometry, allocation and optional capture I/O guards propagate
failures. Both initialized arrays are compared in full before timing.
Optional `BITONIC_STATE_DIR` writes all initial input, actual network
output and actual CPU output outside timing, with shape/seed headers.

`make check` tests exhaustive zero-one inputs through width 16, signed
integer extremes, patterns and canaries against the original reference
and an independent test-only comparison sort. It also checks an independent
glibc TYPE3 RNG recurrence across six signed seeds. The full-state checker
`./accuracy --check-dir DIR 25 2` examines EVERY initial and final value:
all input RNG words, all 1,000 value frequencies, and the exact ascending
frequency CDF for BOTH outputs. This counting oracle is validation-only.
Integer comparisons are exact; no floating-point accuracy tolerance is
introduced. RNG replay is specifically glibc-compatible, not a claim that
C `rand` is portable across libc implementations. No measured GPU parity
or full-size sanitizer run is claimed by the bounded tests.

Original source copyright: Copyright © 2020 Intel Corporation,
SPDX-License-Identifier: MIT, retained in the source and reference bodies.
