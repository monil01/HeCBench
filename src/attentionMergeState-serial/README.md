# AttentionMergeState scalar source port

`make all check`; `make run` executes every original Make command:

```
./main 1024 32 128 1000
./main 1024 64 128 1000
./main 1024 128 128 1000
./main 1024 256 128 1000
```

No attentionMergeState entry exists in the current benchmarks.yaml. Both
original OMP/CUDA Makefiles specify these four shapes; old serial Make listed
only heads32. All are restored, without a repeat cap or smaller replacement.

Authority is the complete OMP driver (including its SYCL CPU-reference header)
and CUDA driver/reference. OMP has two authored algorithms for FP32/FP16:
headwise scalar math and 128-logical-lane, 16-byte packed math. Both execute
100 physical warmups, then repeat physical timed calls, in original ordering.
CUDA additionally instantiates BF16 in the packed algorithm: retain its100
warmups/repeat calls, without inventing a scalar BF16 timed family. Five
actual dtype/algorithm families per command. Existing source templates are
retained, not a new template framework. No authored SIMD/concurrency/offload.

`kernel.cpp` contains literal OMP computational bodies. Packed loads/stores
use16-byte memcpy to scalar pack arrays instead of incompatible aliasing
through an unsigned-vector struct. Logical block/lane/pack indices, guards,
FP32 exp/log/scales and multiply/add order are preserved. Packed math is
repeated per logical pack, not hoisted to a cached per-head table. LSE is
published only by pack0. `-ffp-contract=off` makes the source's explicit
multiply/add order deterministic. CPU libm is used; no GPU expf/logf bit or
performance parity claim. No computation from the CPU oracle is production.

`source_cpu.cpp` is a literal owned extraction of
`attentionMergeState-sycl/reference.h`, whose computational loop matches the
CUDA reference. No sibling/nonserial includes or OpenMP header dependency.
`source_audit.py` token-compares the scalar kernel, CPU loop, xorshift/fill,
and packed body modulo pragma removal/alias-safe16-byte operations. Original
CUDA packed expressions are also checked/read manually, not GPU-executed.
Repository BSD3 license applies; copy in LICENSE. Sources have no local
additional license.

RNG is xorshift32(13,17,5) with **per-index state=1234 XOR idx** (truncated
uint32), high24bits times2^-24. Four full input fills EACH use seed1234 and
scale=1.f/sqrt(float(head_size)). Hence source prefix/suffix output arrays
are equal, as are prefix/suffix LSE arrays; this is source behavior, not a
production shortcut. All fills still run independently with separate storage.
Despite the source comment '(0,1)', the actual uniform interval is [0,1).
FP16 is true2-byte_Float16; BF16 is a2-byte scalar storage adapter with
round-to-nearest-even conversion. Arithmetic is FP32 before output casting.
NaNs remain quiet NaNs; CUDA-specific NaN payload equality is not claimed.

Original absolute output/LSE epsilon1e-3 is unchanged. Native warmup checks
remain and supplemental full final-state/finiteness checks report real
failure exits; exact source bits are additionally logged/checked by the
independent capture validator. No tolerance widening. Source +inf LSE is an
invalid-state sentinel mapped to-inf, not an infinitely dominant probability.
One finite state survives, but both-invalid states yield-inf-minus-inf and
NaN. NaN LSEs propagate; zero weight times infinite output also yields NaN.
Those singularities are explicitly retained/tested, not replaced by arbitrary
zero/finite output. Original `fabs(NaN)>eps` can miss NaNs; diagnostics classify
them explicitly. Generated standard inputs are finite, not singular.

CLI accepts positive tokens/heads/dimension/repeat. Complete packs require
dimension multiple8 for all dtypes. Dimension <=INT_MAX preserves the scalar
source's signed d loop; packed grid must fit original uint32, and allocation
products must fit size_t. Repeat accepts through INT_MAX. Malformed/zero/
negative/overflow/partial-pack inputs fail before allocation. This defines
unsafe/undefined nonstandard inputs, without restricting original standards.

`check` independently tests all16-bit encodings and known RNE boundaries,
GF(2) bitwise RNG propagation, unequal-input/unequal-LSE operators, non-full
logical grids, null LSE output, poisoning/repeated publication, Inf/NaN and
large/nearby LSEs. Independent math uses LD log1p/exponential differences and
logistic weights, plus convex blend/interval identities, not a second call
to production. LD and exact IEEE analysis occur in diagnostics ONLY. Source
CPU bits and source1e-3 absolute tolerance are checked alongside independent
operator/LSE errors. Quantization/FP32 limits are measured, not hidden.

## Lossless capture and budget

`ATTENTION_CAPTURE` names an existing owned output directory. Every input and
every warm/final output+LSE tensor view is observed outside timing. Whole
actual arrays are compared byte-for-byte before sharing an existing prefix;
otherwise actual bytes are written (with a unique fallback on disagreement).
No RNG regeneration, sampling, expected-output substitution or production
reuse. Each view and full-comparison receipt is in observations.tsv. Four
shapes have128 total views (FP32/FP16:12each, CUDA BF16:8 per shape).

Source identical seed pairs yield actual output equal to input; smaller
shapes have actual prefix-identical data. **These identities are checked over
all bytes, not assumed.** Max input blobs FP32/FP16/BF16 total268435456bytes;
merged-LSE max1048576bytes. Forecast269484032bytes plus descriptors and build
artifacts, under500MB total private budget. Capture enforces500MB data cap
and fails honestly on unexpected growth, never drops data. Existing prefix
views remain valid as files grow across shapes. Each of the four actual input
initializations and all100+1000 kernel calls still run. Capture timing is not
included in kernel timings. Warm/final snapshots, not every repetition's
intermediate snapshot, are captured; no intermediate accuracy claim.

`./check --capture DIR N H D` reads every recorded actual input/output/LSE
element for that shape, verifies all32 views, compares full source CPU and
independent math, with zero production kernel calls. It does not regenerate
expected data in place of missing captures. Raw blob/descriptor SHA256s,
frozen source/binaries, actual exits, and all build/SAN/CMake/CLI receipts live
in `.porting-state/porting_logs/attentionMergeState-serial/`. Full native runs
are once-guarded; root should validate existing receipts rather than rerun.
