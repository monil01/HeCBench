# QuantBnB: literal scalar OMP source port

`make all check`; original `make run` is `./main 16777216 100` (all original
Makefiles). YAML has no test metadata. Native activates STOCHASTIC0 only,
all100 physical calls, no warmup/repeat cap/cache/nearest-library replacement.
Original STOCHASTIC template body is literal in kernel.cpp; existing branch1
is retained but NEVER instantiated/executed. Only existing source templates
are used. Separate production TU/no LTO prevents repeat-loop elimination.
No authored SIMD/concurrency/GPU/toolchain requirement.

The owned code.h is byte-identical to CUDA's original256float table. No
recalculation/normalization/precision upgrade. Default build requires no
sibling includes. FP32 pivots/midpoints/order/strict comparisons and native
exactmemcmp(out,ref,n) are preserved. `source_cpu.cpp` separately extracts the
literal original host/device quantizer into its own namespace/TU, not a call
to production. Input initialization preserves source order: mt19937seed19937,
normal_distribution<float>(0,1), A[i]=draw then ref[i]=CPUsource(A[i]) BEFORE
next draw. Math checking is genuinely separate from those source bodies.

## Exact source classification, not an ideal-nearest claim

There are7steps64/32/16/8/4/2/1 from127. The first6 change parity by even
numbers; the last±1 makes final pivot EVEN. For the strictly increasing native
table, final pivot2k has adjacent odd neighbors2k-1/2k+1 (bounded endpoints).
Below it, strict x<rounded(lower+val)/2 selects lower; above it, strict
x>rounded(upper+val)/2 selects upper. **At a rounded midpoint equality keeps
the even pivot**. Thus each adjacent boundary belongs to its even INDEX,
not always lower index and not IEEE mantissa parity.

Independent interval math constructs every adjacent exact LD midpoint, forms
its IEEE FP32 RNE bits independently, and binary-searches those boundaries
with the proved index-parity inclusion rule. Native codebook sums/midpoints
are finite normal values, so power2 scaling commutes with RNE; diagnostic
also verifies every independently rounded threshold's bits against source
float sum/half. This is NOT the production seven-pivot search.

A second independent oracle finds real LD nearest adjacent code distances,
using even-index preference only on EXACT equal distances. Every actual
code difference is printed with input bits, indices, code values and real
distance excess; count/max are reported. No tolerance is invented for this
physical criterion. Controlled rounded-midpoint/nextafter probes expose55
strict real-nearest counterexamples, max excess5.9604644775390625e-8. These
are original FP32 semantics, not hidden port fixes. Source/rounded PASS is
NOT ideal-nearest PASS. Full actual checker returns3 for ANY strictly worse
distance; root direction is required before accepting a qualified source
contract. Do not widen tolerances or change production precision to pass it.

`check` tests all256 exact codepoints and adjacent floats, all255 rounded
midpoints±nextafter, both index parities, saturation, signed zero, tails around
256, guarded repeated writes and independent RNG. It reports source NaN->0,
+Inf->255,-Inf->0 without inventing meaningful NaN-nearest distances. Custom
constant/descending/NaN tables are compared with literal source behavior;
they are NOT silently sorted/repaired or claimed valid nearest quantizers.
Native domain is the finite monotonic original table and finite Gaussian A.

## RNG evidence and limits

Exact std MT/normal replay is checked on EVERY actual input. An independent
624word MT uses wide seeding arithmetic and one in-place cyclic twist, known
MT reference outputs, and independently implemented tempering. A separately
derived Marsaglia polar sampler follows prescribed FP32 canonical conversion,
rejection/radius/log/sqrt rounding, saved-x/returned-y ordering, final stddev1/
mean0. This is diagnostic ONLY, not a replacement production RNG. It is
verified against actual libstdc++13 headers and all actual Gaussian bits.
It still uses host float libm and does NOT claim cross-stdlib or cross-libm
normal-distribution bit portability. Source/RNG header provenance is recorded.

OMP is the clean algorithm authority. Complete CUDA/helper audit found NUM4
with TH256/BLOCK_SIZE256: guarded blocked loads leave inactive thread-local
vals uninitialized, yet all NUM slots are quantized before guarded store.
Do not reproduce/claim undefined CUDA equality. No GPU available: read-only
source/body audit only, no GPU numerical/performance parity.

CLI positive repeat accepts through INT_MAX. Positive size_t n must keep the
original OMP ceil(n/256) grid inside signed int and n*sizeof(float) in size_t;
on this host max=549755813632. Parser boundaries are tested without huge
allocation/calls. Invalid/zero/negative/overflow inputs fail before allocation.
The quantizer API itself preserves original finite/NaN/Inf/custom table
branches; guards do not silently change their behavior. Native generated-
input finiteness and real failure exits supplement original exact memcmp.

## Actual captures / lifecycle

QUANT_CAPTURE names an existing owned directory, QUANT_LABEL the build.
Capture actual A/out/ref/code, outside timing, complete raw100664320bytes.
Later Make/CMake observations share only after WHOLE actual-byte comparisons;
fallback stores actual different bytes, no expected regeneration/sampling/
deletion/production feeding. Source input/reference interleaving and all100
output computations still run. Final output only, no per-repeat snapshot
accuracy claim. Preflight<=300MB COMPLETE private artifacts: expected~101MB
raw +<30MB builds, even two distinct rawsets~201MB fit. Data cap260MB reserves
artifacts. Each requested original Make+CMake native runs ONCE sequentially
with separate once guards/actual exits/frozen hashes, never duplicate live.

`check --capture DIR LABEL 16777216` reads ALL actual fields, verifies table
bits/source/RNG/rounded classification and ALL real-nearest discrepancies,
with ZERO production calls. Missing capture is a failure, never regenerated.
Return0 means source/rounded AND actual real-nearest criteria pass; return3
means source/rounded pass but strict real-nearest FAIL. On3 the lifecycle
checkpoints/asks root, without fake ideal acceptance or changing semantics.
Other full-artifact validators await root direction on that case. Root alone
reviews/commits; all receipts under matching private porting log directory.
