# ADAM serial host benchmark

Modified host integration of the original OMP source, preserving its inherited
FP32 update arithmetic. Original standard remains `make run`, **`./main 10000
200 100`**: 10,000 coordinates, 200 bias-time steps per call, 100 actual calls,
200 million production coordinate updates, followed by the original full CPU
reference check. There is no external dataset. Seed19937 `std::mt19937`, four
uniform float draws per coordinate initialize m,v,g,p (r copies p).

Source constants: step1e-3, decay0.5, beta1=0.9, beta2=0.999, scale256,
**OMP eps1e-10**, mode0 (epsilon under sqrt). CUDA driver differs at eps1e-8;
it is not substituted. Mode1 (epsilon outside sqrt) remains in inherited code
and is tested as a source kernel variant, not added as a new CLI mode. Bias
time resets to 1 at each call; parameters and moments carry across calls.
No moment resets or repeated-work caching are introduced. Existing m/v
snapshot/restore outside timing is necessary to emulate OMP map(to:) host
copies for the original reference helper; the reference still starts from
original m/v and r. No new template definitions were introduced: the source's
existing adam/reference templates are retained.

Changes are host CMake integration, Make dependency/phony/host build hygiene,
strict positive CLI/INT_MAX overflow guards, all seven allocation checks,
failure exit on native FAIL/nonfinite values and optional out-of-timing state
capture. No production update expression, seed, float precision, constants,
source `1e-3f` absolute tolerance, work or repetitions are changed. Build flags
disable compiler vectorization; no fast-math or precision workaround is used.
The original Apache2/MIT attribution and LICENSE remain intact.

`ADAM_STATE_DIR` enables phase0 initial, phase1 immediately post-production
before m/v restore, phase2 post-original-reference snapshots. Each frame is
28+20*n bytes: uint32 magic0x41444131, version1, phase,n,steps,repeats,mode0;
then FP32 m,v,g,p,r in that order. I/O is outside timing. It is optional and
errors return nonzero. Native timing/PASS/FAIL/checksum labels are preserved.

## Independent verification

`make check` tests both inherited modes, exact one-step dyadic math, epsilon
placement, source CPU equality, repeated-call bias reset, zero/negative/tiny/
large gradients, and geometric decay. `check/accuracy.cpp` also validates
captured actual states against the unchanged original read-only CPU helper
(`../adam-cuda/reference.h`) in full. This source control is not described as
independent math. A separate oracle solves constant-gradient moment recurrences
in closed form, then forms a geometric weighted forcing sum for parameters
using long-double arithmetic. It does not call production/reference, nor
reuse their stepwise FP32 recurrence. It checks all coordinates within the
unchanged source absolute tolerance1e-3, retaining the source call-time reset.
Production remains FP32; extended precision is test-only.

An independent integer MT19937 plus libstdc++ one-draw float mapper reconstructs
all40,000 native RNG draws bit-exact, including initial r=p. All actual
production m/v/g/p fields and reference r/m/v fields are compared bitwise to
the full original source CPU replay. Input gradients remain unchanged and
all fields must be finite. Neither a checksum-only nor production-twice check.

```sh
make -C src/adam-serial main accuracy check
python3 src/adam-serial/check/gates.py .porting-state/porting_logs/adam-serial/root-gates
# Validate existing full standard evidence, without repeating native:
src/adam-serial/accuracy .porting-state/porting_logs/adam-serial/standard-state 10000 200 100
```

Gates cover standalone CMake/build/ctest, ASan/UBSan/leaks, invalid CLI, seven
allocation failures, optional state I/O failures and corrupted-state rejection.
`check/faults.cpp` is test-only. `check/run_standard.py` provides a foreground,
one-shot original Make run and durable actual exits, hashes, source/math and
checksum receipts. Root reviews and commits; accelerator execution is not
claimed. Cross-model comparison uses the exact original CPU source helper,
with OMP rather than differing CUDA epsilon documented explicitly.
