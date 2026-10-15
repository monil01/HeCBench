# Hellinger plain scalar serial

## Source work and variants

Original OMP preferred: fixed M768,N1536,P3072, `./main 100`, VERIFY=yes and
FP32 default, FP64 optional. Both default/supported full standards keep all100
physical i-j-k kernel calls, everyrow, sqrt of FP product, FP running sum,
`value=1-sum; gate=!signbit(value); sqrt(gate*value)`. No row/column cache,
BLAS, zero sink, generic solver, SIMD, threads, templates or reduced workload.
Each call has3623878656terms, each100-call precision362387865600terms.
Separate opaque TU/noLTO prevents repeated call elimination; vectorizers off.
No fastmath/FMA/precision/tolerance policy workaround introduced.

Four original typed arrays allocated: a[M][N],b[N][P],c_host[M][P],c_back[M][P].
All a filled with source FP1/N. `srand123`, exactly4718592rand()%256 values in
row-major b, then source FP column sum and per-element FP normalization.
Original owned verify.h is byte-identical to upstream and independent of any
sibling build dependency. Its full i-k-j CPU evaluation computes EVERY row,
then original ValueSame uses strict abs difference<1e-5 and prints PASS/FAIL.
Wrapper also propagates failure as exit1. VERIFY=no retains four allocations,
omits original verification and does not read/capture uninitialized c_host.

FP64 and VERIFY yes/no get separate Make binaries/objects so flags cannot
accidentally reuse the default binary. `make FP64=yes run` uses main-fp64;
default Make still uses main. Standalone local CMake FP64/VERIFY options mirror
original, no GPU runtime/helper dependency. Default CLI is only positive int
repeat; no reduced-shape/precision environment option. Small shapes live only
in tests that call the full original algorithm.

CUDA kernel maps16x16lanes with row/col guards to the same i-j-k computation.
Its FP64 result cudaMemcpy uses sizeof(int), only half the double buffer;
clean OMP/fullhost semantics are authority, no literal GPU/offload parity is
claimed. All OMP/CUDA sources/recipes/verify.h/YAML read; root BSD license kept.

## Source versus mathematical quality

Native/source agreement is distinct from independent accuracy. The checker
tests long-double affinity using ACTUAL normalized inputs, actual sqrt-vector
Hellinger distance, and ideal probabilities from exact integer column totals.
Ideal distance uses .5*sum((sqrt(1/N)-sqrt(raw/column_total))²), independent of
the source evaluation. Every a and b field is checked against source seed/
normalization; only AFTER every actual a element in every row is checked
uniform does the independent oracle reuse column results. Production never
does that. BOTH c_host and c_back fields are compared to all three truths.
Errors/max column-mass/normalization deviations are reported, native strict
abs1e-5 retained, no blanket accuracy PASS inferred from source agreement.

Known delta/disjoint/uniform probability fixtures, varying rows, signedzero,
NaN behavior, boundary shapes and full-sized uniform-column diagnostics keep
source signbit semantics. In particular gate*negative produces -0, not fmax0.
Source math failures return diagnostic exit2 and must be disclosed; no clamp,
precision upgrade or tolerance relaxation may conceal them. All current
bounded fixtures meet original1e-5; actualfull diagnostics decide readiness.

## Captures / budget

HELLINGER_CAPTURE_DIR saves complete typed a.bin,b.bin,c_host.bin,c_back.bin
after kernel timing/CPU verification (c_host omitted for VERIFY=no). Raw sums:
10616832elements/precision; FP32=42467328bytes; FP64=84934656bytes.
Both full1-call diagnostics plus both full100standards forecast254803968bytes,
plus smalltest/log/objectartifacts, safely below authorized **500000000bytes
all-owned artifact budget**. Preflight checks actual private totals/filesystem
before expansion; no otherport artifacts deleted or duplicate full jobs.

## Lifecycle / review

`make check` executes82boundedsource/math/SAN/CMake/CLI/alloc/I/O/corruptiongates,
never fullshape/full100. Originalverify is owned and pinned byte-identical.
Full one-call diagnostics (bothprecisions, one-shot guard):
`python3 check/run_standard.py --diagnostic`.
After diagnostics/source/math exit0 andallothergatesclosed, freeze andlaunch
one sequential original100-call run perprecision:
`python3 check/run_standard.py` (managedforeground, no detach).
Durable exactcommands/PIDs/logs/realexits/runtime/frozenhashes/captureSHA and
fullfieldmath are private .porting-state/porting_logs/hellinger-serial/recovery/.
No standardPASS before bothreal native+math0 andfinalhashchecks.
Completed receipt/checksum check (NO native rerun):
`python3 check/run_standard.py --verify` (add --diagnostic for diagnosticproof).
Long sole frozen fullstandard may be handed to coordinator only after other
gates/fullshapeone diagnostics close. Coordinator reviews/commits/reassigns.
