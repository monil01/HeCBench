# GLU serial source reference

Plain C++17 host implementation of the complete `glu-omp/main.cpp` kernel,
audited against CUDA. `kernel.cpp` preserves the literal scalar loop/body,
removing only the OpenMP pragma. Owned `reference.h` copies all original CUDA
CPU helper bodies verbatim with include guard/standard includes; no sibling
source include or GPU/OpenMP runtime. Original PyTorch/Caffe2 license copied.
No authored templates, SIMD, concurrency or alternate GLU algorithm.

`make run`: **3 1024 100**, original Make/YAML, not old3 64 3.
Input_dim=-1..5 gives axes **2,0,1,2,0,1,2**. EVERY iteration computes original
CPU `ComputeGlu`, then EVERY100 physical production calls; total **700calls**
per original run. No axis/result/sigmoid cache or skipped repeats. Separate
TUs/`-fno-lto` retain calls. Kernel arithmetic remains FP32
`x1 * (1.f / (1.f + expf(-x2)))`, original M/split/N flattening and expf.
No higher-precision production, fast-math, reassociation or FMA contraction.

Source CPU helper deliberately uses stable sigmoid: expf(x)/(1+expf(x)) for
negative x, reciprocal form otherwise. It can differ in low bits from the
kernel; native **absolute1e-3f** check retained unchanged. Independent source
check additionally compares actual output bits to the literal kernel-order
expression, while real-math accuracy uses long-double logistic identity
`(1+tanh(x2/2))/2` times actual x1, also abs1e-3. These are distinct checks;
passing source CPU tolerance is not falsely called bit equality to that helper.
Native checks explicit finite outputs/references instead of NaN comparison gaps.
Original timing scale `(nanoseconds*1e-3f)/repeat` and uninterrupted timed loop
preserved. Supplemental verification/file I/O occurs outside timers and may
affect caches/walltime; no GPU performance/numerical-match claim.

## Input, copies, defined outputs and safety

Original `default_random_engine(123)` and `uniform_real_distribution<float>`
[-6,6] fill all1024^3=1,073,741,824 input floats (4GiB), same draw order.
Three FULL source host arrays X/Y/Y_ref each4GiB are preserved. Explicit plain
d_X/d_Y buffers each4GiB project source target map/input/output copies: full
input copied once, full output copied after EVERY one of7 iterations. These
are ordinary host malloc buffers, not an MPI/GPU API shim or production feed.
Conservative native allocation **20GiB RAM** plus small stream buffers.

Kernel defines only FIRST nelems/2 output floats (2GiB). Original full output
update includes an unwritten suffix. P1 zeroes just that unused d_Y suffix once
outside timing, so full copies are defined; suffix is never labeled computed
GLU output or included in output captures/math checks. Y_ref suffix is not read.
P1 strict positive CLI, dimensions1..64, source-int-index product<=INT_MAX,
allocation/evidence guards, and nonzero error/FAIL replace undefined failures.
Odd dim source skip behavior preserved, including all7 skips for3 3 2.

## Independent verification

`make accuracy; ./accuracy`: mixed-radix coordinate/inverse bijections, disjoint
x1/x2 source halves, complete small tensors/tails/dimensions1..4, zero gate,
signed/zero/asymmetric products, complement identity and saturation fixtures.
Every actual output: exact kernel-order source expression, original stable
CPU abs1e-3, independent long-double sigmoid product abs1e-3 and gain bounds.
No production kernel call is used to generate the mathematical oracle.

Every input bit independently verified using minstd_rand0 integer recurrence
16807*state mod2147483647, seed123; integer-only FP32 RNE conversion, exact
power2 canonical scaling/clamp then rounded multiply12/subtract6. This matches
the inspected libstdc++13 canonical<float>/uniform-real implementation (one
draw per float), including forced endpoints/clamp fixtures. Production keeps
the original standard-library RNG; certificate is for tested libstdc++/host,
not a universal default_engine/distribution bitstream across implementations.

## Actual evidence, preflight and honest repetition provenance

User approved owned `/tmp/hecbench-glu-evidence.Dt5tXh`; all large data stays
there, retained recoverably. Never delete/move other artifacts. Home logs/builds
remain under200MB. Pre-allocation forecast: input4GiB +three actual unique axis
outputs2GiB each =**10,737,418,240B** plus456B contract metadata for default,
below14GB budget. Home near11GB free is NOT used for these arrays. Resource
runner checks /tmp>=15GB before capture and MemAvailable>=24GiB before every
full-shape process; fail safely without downsizing. Initial available RAM~986GiB.

`GLU_CAPTURE_DIR=directory` exclusively creates actual raw `input.f32`, first
observed `axis-0.f32`/`axis-1.f32`/`axis-2.f32` plus `contract.bin`. EVERY actual
repeated-axis final output is byte-compared to stored same-axis field BEFORE
overwrite, then tagged alias. No expected regeneration, sampling or silent
deduplication. Source CPU computations still execute on all seven iterations.
`GLU_COMPARE_DIR` reads same files and compares every actual input/final output
byte; file data NEVER supplies production input/output or replaces a call.

Full-shape ONE-REPEAT fixture produces the sole actual snapshot for pre-standard
whole-artifact checks. Header honestly records1, never called native100. Both
later original Make100 and CMake100 independently generate original input,
perform all700 calls and all7 CPU references/copies, compare all7 final actual
fields to the same immutable validated snapshot, and create NO second captures.
Different captured/current repeat counts are explicitly printed; shapes, RNG,
layouts, every actual byte and phase order must match. No per-call overwritten
history claimed. Fixture/correctness alone is NOT original native completion.

Wire format: local native-endian raw FP32 fields. Contract8uint64: magic0x474c5531,
version1/ndims/dim/capturedrepeat/nelems/number-even-iterations/seed123. Each
ordered7uint64 record: input_dim+1,axis,firstSeen,m,split,n,outputwords.
`./accuracy directory` reads EVERY actual input and unique output word; actual
alias certificates correspond to prior full native byte comparisons. All seven
logical fields are covered without multiple copies of identical actual arrays.

GPU unavailable: original CUDA/OMP source audit only. Source expf/device-library
rounding may differ; no GPU numeric or vectorization-performance match claim.
Sanitizers cover bounded native and whole-artifact verification, NOT full native
100 under SAN. Private manifest/checkpoints record actual jobs/exits/hashes.
