# RMSNorm serial source reference

Plain C++17, standalone host build, no OpenMP/GPU runtime or sibling source
includes. Kernel bodies are literal `rmsnorm-omp/main.cpp` with pragmas and GNU
restrict qualifiers removed; the block argument remains a scheduling label.
`reference.cpp` is a separately compiled literal `rmsnorm-cuda/reference.h`.
`common.cpp` retains OMP's exact rand expression and FP32 validation criterion.
Repository BSD3 license copied in LICENSE. CUDA reduction/utils were read-only
audited (AMD copyright and absent referenced local LICENSE noted); no CUDA helper
code was copied into this CPU implementation. No rmsnorm entry exists in current
benchmarks.yaml; all original Make recipes agree on the two standard commands.

`make run` executes BOTH **1 12288 1000** and **1024 12288 1000**. Each process
seeds `srand(0)` once, draws input[N*H] then gamma[H] with the source expression
`rand() / (float)RAND_MAX * 2.f - 1.f`, and computes the CPU reference once.
The six blocks32,64,128,256,512,1024 each get kernel1 and kernel2 correctness
calls (12), then kernel1 gets1000 physical calls at each block, then kernel2
gets1000 at each block. Total **12012 actual kernel calls per recipe**.
No reduced shapes/repeats, cached mean/output, skipped row, or result copy as
production. Separate TUs and `-fno-lto` retain every timed external kernel call.

Canonical serialized OMP reduction is FP32 ascending `m += x[i]*x[i]`, FP32/H,
`1.f/sqrtf(m+1e-5f)` and left-associated FP32 `x*s*gamma`. Two source bodies are
retained separately, not a kernel invoking the truth helper. No higher precision
production or alternative RMS algorithm. `-ffp-contract=off` fixes square and
addition as separate source FP32 operations (no fused multiply-add contraction).
No fast-math/reassociation flags. Compiler auto-vectorization is not authored SIMD.
Original timers and bandwidth arithmetic preserved; only actual timed calls
between start/stop. Evidence/validation after stop can perturb subsequent cache
state and wall time, but is not included in reported compute timing.

Source native tolerance unchanged: `1e-5f + abs(cpu_reference)*FLT_EPSILON`.
Safety P1: reject malformed/nonpositive/overflow sizes; check allocation/I/O and
explicitly reject nonfinite output/reference rather than the NaN comparison
loophole. Nonzero failure exit and FAIL; source finite standard passes print PASS.
Both original correctness checks and EXTRA final-timed source checks are performed.
Block labels do not change the canonical serial fold. CUDA uses UNROLL4 (or1
tails), per-lane sums, XOR warp reductions, shared warp sums, then rsqrtf; this
is a different FP32 reduction/normalization order. GPU unavailable: read-only
source audit only, **no GPU numerical match claim**.

## Independent accuracy

`make accuracy; ./accuracy` tests zero/constant/signed inputs, gamma gain/zeros,
odd/tail rows and H1/3/31/32/33/127/257/1025, all12 family/block combinations,
source exact arrays and nonfinite rejection. `./accuracy --shape N H` is a
bounded all-field audit, NOT native1000 credit; both full original shapes were
audited before full standards. Source CPU output must be **byte-exact**.

Ideal oracle computes compensated long-double meansquare, gain
`1/sqrt(mean+longdouble(1e-5f))`, affine gamma output and energy identity from
actual input floats. Every output must satisfy the SAME source tolerance formula
against ideal (no widening). Energy discrepancy bound follows algebraically from
that unchanged per-output criterion. Production never calls this oracle. Standard
large-shape bounded audit:163,614,733 checks, max absolute ideal3.94691592189e-6,
maxcriterion ratio0.386813737141, zero failures. Ideal agreement does not assert
bit equality to arbitrary GPU reduction trees, or robustness for overflowing
arbitrary real inputs outside source's generated[-1,1] range.

RNG independently reproduced by glibc TYPE3 additive feedback (31words, sep3,
Park-Miller initialization, seed0->1,310warmup), checked against known first draws.
Every actual input/gamma word checked with independent integer RNE int-to-float
rounding followed by exact power-of-two scaling/long-double subtraction rounding.
Source generation remains libc rand, not the audit RNG. libc rand is platform
dependent; this independent RNG certificate is for the tested glibc RAND_MAX
2147483647, explicitly checked, not a portable-libc bitstream guarantee.

## Every ACTUAL final timed field / storage preflight

Optional mutually exclusive `RMSNORM_CAPTURE_PREFIX=path` and
`RMSNORM_COMPARE_PREFIX=path` create/read `<path>-N-H.bin`. Capture exclusively
creates files; never overwrites an existing capture. Only the ORIGINAL full1000
Make run creates the two full-shape captures. No preflight full-shape raw copies
or CMake duplicates. Actual first FINAL TIMED family1/block32 output stored,
never a correctness warmup. EVERY other final timed output is compared byte for
byte against that actual field BEFORE overwrite, then a labeled dedup record
is written. No regenerated/sampled/cached production fields. If byte equality
fails, capture fails rather than silently discarding a differing variant.
Source CPU reference output is stored separately even when byte equal. Native
also validates every final timed array against the source tolerance.

Wire format (native-endian local verification, not cross-platform interchange):
8uint32 header magic0x524d534e/version1/N/H/repeat/12/seed0/floatbytes4;
actual input[N*H], gamma[H], source CPU output[N*H]; 12ordered4uint32 records
family/block/storedFlag/wordcount. First record stores actual timed output[N*H],
other records dedup only after actual full memcmp. CMake runs ALL native1000
work then compares every actual timed array against this same immutable capture.
`./accuracy capture.bin` verifies every captured word/RNG/source/ideal and all12
logical final-timed fields. Live export logs plus frozen exporter provenance
certify dedup byte equality; capture does not claim overwritten intermediate calls.

Exact storage preflight, announced before expansion:
`bytes = 12*N*H + 4*H + 224` -> small196,832B, large151,044,320B,
combined **151,241,152B**, plus tiny fixtures/compiled logs, well below agreed
**500MB total**. Original capture formats are raw and lossless. File creation
checks a conservative per-file400MB ceiling before writing; assigned standard
total preflight above, no duplicate large artifacts or deletion of peers' files.
Private manifest/checkpoints contain actual exits, hashes and final verification.
Full native PASS requires BOTH original recipes in BOTH Make and CMake to finish;
bounded math or correctness warmups alone are never native completion.
