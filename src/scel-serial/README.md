# SCEL, plain C++ CPU serial

`make && make run` executes the ORIGINAL standard `./main 2048 50176 100`.
Standalone CMake: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`,
`cmake --build build`, then `build/main 2048 50176 100`.
`make accuracy && ./accuracy` runs bounded source/math/RNG fixtures.
No external data/runtime, authored templates/SIMD/concurrency/offload.

## Actual source contract

Sources read: ../scel-omp/main.cpp, ../scel-cuda/main.cu/reference.h and all
Make/CMake recipes. Original PyTorch/Caffe2 license retained in LICENSE;
numeric helpers copied locally, no nonserial source edits or builds.

This is SIGMOID cross-entropy, NOT softmax. Three mode combinations in source
order (logD,unjoined)=(0,0),(1,0),(0,1). All scalar FP32 helper expressions,
branches, expf/logf, signs, grouping, division and reductions are preserved.
For exact real arithmetic, the output means are respectively:

```
softplus(x) - x*y
(2*y-1)*softplus(-x)
(1-y)*softplus(x) - x*y
```

These identities are TEST-ONLY, NOT substituted production formulas. The
literal source uses logf(1+expf(-abs(x))) and its original logD subtraction;
rounding/tiny-log cancellation is retained. Unjoined mode takes precedence
if both flags true. No generic BCE/softmax/library replacement.

Production scalar kernel body is the previous working serial body verbatim
except external linkage/extraction into kernel.cpp. All outer rows and
contiguous inner entries visited in increasing order. Original OMP has an
unspecified parallel reduction; original CPU reference and current serial
use this canonical FP32 left fold. CUDA256strided lanes/CUB block reduction
have different rounding. No claim of matching an unspecified GPU tree. The
old serial strict-FP flags are retained; original OMP -ffast-math/vendor GPU
fast math are not imported to reassociate this accuracy reference or erase
finite checks. No precision upgrade, widened threshold or reduction omission.

RNG remains default_random_engine(123), normal_distribution<float>(0,1),
alternating logit and target draws, adding1.f to targets. Targets are NOT
binary or restricted to[0,1]; loss may be negative. Input count is
(outer+1)*inner, including the entire extra unused row initialized in source.
At standard shape that is102810624elements EACH in logits and targets.
No initialized row or RNG draw omitted. No warmup. Inputs unchanged between
repeats; exactly100 physical kernel calls in EACH of3modes, total300calls
and30828134400contributing-element visits. Separate kernel/helper TUs and
no LTO keep repeated calls physically present, no result/logit cache.

Native reference.cpp preserves original reference.h helpers and CPU loop
verbatim in source_cpu namespace, independently compiled from production.
All outputs still use unchanged absolute1e-3 native threshold. Added finite
guards reject NaN; native FAIL exits2, malformed CLI/allocation/I/O exits1.
Positive strict integers and source signed-int index/byte-size overflow
checked before allocation. Native output/timing label and timing region
(whole repeat loop, no I/O inside it) retained. No synthetic standard data.

## Independent accuracy and capture

`accuracy` uses independent long-double stable log-sum-exp identities above,
not production helper calls, to calculate ideal losses. It checks EVERY
actual contributing term and row mean at unchanged absolute1e-3 and checks
production-helper/source-helper bit equality separately. Every actual final
row output is also bit-compared against original CPU reference. There is no
claim that running copied source twice alone proves mathematical correctness.
Known-zero-logit means, binary-label symmetry/nonnegativity, literal unjoined
y=1 linear loss, analytic classification gradients, negative/nonunit targets,
large positive/negative logits, both-flags precedence, tails1..257 and50176,
all-row boundaries and unused-row poison/write sentinels covered in fixtures.

On this libstdc++ host default engine is minstd_rand0. An independent integer
Park-Miller recurrence (known seed1 bits) and scalar polar normal transform
verify EVERY actual initialized input bit, including extra row. A100000draw
standard-library comparison first checks this platform-specific RNG control;
production still uses original standard classes, never this test generator.
Cross-library RNG/libm identity is not promised. GPU unavailable: complete
read-only OMP/CUDA source audit, NOT a GPU-execution/match claim.

Optional `SCEL_CAPTURE=/owned/file.bin` exclusively writes complete actual
inputs before timing and each mode's final output after its timed loop.
`SCEL_COMPARE` executes all work and compares ALL those bytes against the
same file; mutually exclusive, no second large capture. Header5nativeuint32:
magic0x5343454c,outer,inner,repeat,mode_count3. Then102810624FP32logits and
same-sized FP32targets at standard, then for each mode two uint32flags and
outer FP32outputs. Standard file **822509612bytes**, well below2GB.
`./accuracy file.bin` validates every field/RNG bit/source output/ideal term,
including EOF/mode order. Inputs are captured once, not sampled or accepted
merely by hash. Every field of all3final actual output arrays is present;
overwritten intermediate repeat outputs are NOT separately saved/claimed.
The pure source functions and unchanged inputs imply equal repeat outputs,
but all100physicalcalls are still performed. Capture I/O outside original
timed loops may affect cache state; timings are actual host evidence, not
GPU-comparable performance claims. All repeat/gate logs and freeze hashes
are coordinator-review evidence in private logs, no automatic commits.
