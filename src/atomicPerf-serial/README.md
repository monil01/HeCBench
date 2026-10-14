# atomicPerf serial repair

Host C++17, no OpenMP runtime/stubs, threads, authored SIMD, GPU or vendor
toolchain. Existing seven production templates are retained, not replaced by
a generic framework or analytical result calculation.

```
make
make check
make check_state
make run
```

`make run` is the ORIGINAL `./main 1024`: n=1548288, array1024, block256,
6048logicalteams, types double/int/float in original order, all six families,
all1024repeats. Metadata repeat10 is supplemental, not the standard substitute.
There is no RNG or input dataset. Do not duplicate an already-live standard.

## Reachability and preserved source behavior

The three global kernels already had complete OMP i loops. The three shared
kernels had twelve reachable runtime index calls incorrectly replaced by
team0/teamcount1/lane0/lanecount1 stubs. They now execute all requested teams
and all256lanes with original grid-stride indices, modulo32/matching lane or
requested single destination, and phase-separated scratch initialization,
updates and original export predicates. For non-multiple diagnostic n>=256,
source CUDA launch uses floor(n/256); its grid-stride tail remains covered.
Diagnostic-only n<256 uses one team; original native fixed n is unchanged.

IMPORTANT: both original OMP and CUDA say `blockIdx == gridDim`, NOT the last
block. This is unreachable for legal indices. Shared kernels therefore MUST
leave the global array unchanged; correcting the condition to export a last
block result would change source behavior. Nevertheless every shared increment
still executes. Scalar volatile views/scratch ensure compiler cannot eliminate
private work or collapse atomic integer updates. No increment is replaced by a
closed-form sum, cached result or early stop at floating-point saturation.

Original shared scratch is uninitialized. Its private numerical intermediates
have no defined source value and are never exported. The serial port seeds it
zero to avoid undefined reads, with this explicit portability limitation. Added
initialization work is timed; timings do not pretend it existed in CUDA. Tests
compare the same explicitly defined zero-seeded source CPU lowering, NOT the
uninitialized device intermediate. GPU unavailable; no measured GPU match claim.

Global atomic operations serialize increasing source i order, adding source T
one each time. All operands per address are identical, so other legal atomic
interleavings do not change these repeated-addition results. Preserve FP32
saturation at16777216: do NOT use mathematical integer counts as production
floating results. Original exact bytewise memcmp source checks and all18timing/
PASS-or-FAIL lines remain; FAIL now also propagates a nonzero process exit.
Invalid/missing/nonpositive/out-of-int-range repeat arguments fail before work.

## Validation

`accuracy.cpp` observes actual update indices, uniqueness, all per-team scratch
lanes, guard arrays and unchanged shared global outputs. It directly executes
the six existing CUDA kernel bodies lowered separately to source CPU loops in
`source_cpu.h` (same documented scratch initialization), and compares actual
global bytes and each team's scratch. The existing source template bodies are
retained there; no new template framework is authored.

Separate `math_oracle.h` uses closed-form visitation counts and mathematically
derived binary ties-to-even precision/plateau results ONLY as a diagnostic.
Tests include empty/small/tail/full1548288shapes, offsets0/255 and boundary31,
all3types/all6families, repeated calls, mantissa boundaries2^24/2^53, and safe
signed-int upper-bound fixtures. 332478765checks,56104956actualupdates observed;
all6048teams256lanes covered. All comparisons exact, NO introduced tolerance.

Source integer standard is safe: maximum49545248 < INT_MAX; maximum double
integer is also below2^53. FP32 warp-global saturates at2^24 for32locations.
Outside the original safe domain, signed int ++ overflow is undefined in OMP
C++ (CUDA integer atomics have wrapping hardware behavior); no universal
out-of-domain overflow equivalence is claimed or precision-widening applied.

Optional `ATOMIC_STATE_FILE=/absolute/owned/path` records actual arrays after
each family's timed work/source comparison, never feeds computation. All18
arrays/18432typedvalues can be checked independently with
`./check_state file.bin 1024`, including int overflow bound and FP32 plateau.
Original global source CPU reference.h loops remain unchanged and execute all
source repetitions outside timing. Actual standard numerical acceptance must
include this raw-state gate, not merely native PASS markers or exit0.

CMake: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`,
`cmake --build build -j2`, `ctest --test-dir build --output-on-failure`.
ASAN/UBSAN covers the full332478765-check suite and an actual full-source-shape
one-repeat driver diagnostic, with byte-exact native/CMake/SAN arrays. Nine
invalid CLI cases and a clearly diagnostic injected-FAIL/nonzero-return probe
pass. This is NOT a full1024repeat SAN run. Private manifest/checkpoint gives
original-standard real exit, output validation, measured timings and hashes.
