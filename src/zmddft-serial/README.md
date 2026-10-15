# ZMDDFT serial generated-transform reference

Original Make contract remains **`./main 100`**, fixed **256x256x256 complex FP64**
input (33554432 interleaved doubles). The source has exactly three Spiral8.4.1
generated forward kernels, not a PDE/density-functional solver or selectable
transform library. No smaller default, alternate precision or FFT replacement.

`std::mt19937 engine(33554432)` and original uniform_real_distribution<double>
initialize every interleaved real/imaginary component. Four full268435456-byte
arrays x,p1,p2,y remain. Every physical repetition runs stage0 ->stage1 ->stage2
with **16384 teams x64 lanes**, two complete lane phases and a shared2048-double
buffer per team. Both phases retain every generated scalar addition/subtraction/
multiply, constant, integer address and output permutation. All **100** complete
three-stage repetitions execute, no warmup/cached answer/skipped calls. Generated
native disassembly confirms all three calls in the actual repetition back-edge.

Each kernel computes four contiguous256-complex line transforms/team, then
rotates the transformed coordinate to the leading global axis. Repeating the
same source stages three times yields an unnormalized negative-sign 3-D forward
DFT. This interpretation was checked against all source arithmetic/indexing,
not inferred from the name. No additional families/physical equations exist.

## Repair and source fidelity

Six omp identity stubs replaced with explicit team/lane loops. Complete first
phase shared writes precede ANY lane's second-phase reads. The last barrier is
satisfied by completing all second-phase lanes before next team. No cross-team
shared state, reductions, vector intrinsics, authored SIMD, templates, offload,
threads, generic-production FFT, precision change or reassociation is introduced.
All1401 arithmetic/index statements and all512 twiddle literals are lexically
identical among original OMP, original CUDA and repaired production. emit_source.py
checks this and constructs a test-only original-CUDA scalar host adapter, never
using production statements to generate its expected values.

Internal kernel team-range arguments exist ONLY for focused fixtures in the full
original address domain. Their defaults are always0..16384; the original CLI
exposes ONLY positive int repeat and cannot reduce shape/team/lane coverage.
Malformed/nonpositive/overflow repeats, allocations, nonfinite fields or requested
evidence-write errors now fail nonzero. Native timing/checksum stdout unchanged.
Source supplies checksum only, no PASS or numerical tolerance to relax.

## Independent accuracy (not production twice)

`verify.cpp` checks all three source kernels on first/middle/last teams against
original CUDA arithmetic bitwise AND independent256-term long-double trigonometric
sums (test precision only). Zero/impulse/constant/single complex mode/random
fixtures cover all output frequencies, all64 lanes, both phases, twiddle roots,
DC/sign/normalization/layout, Parseval energy. Source CPU adaptation is a fidelity
oracle; direct sums are the independent mathematical oracle. ASAN+UBSAN checks
same physical address-domain fixtures and production negative CLI guards.

`ZMDDFT_EVIDENCE_DIR` optionally saves actual final x,p1,p2,y/twiddle arrays and
counts AFTER timing. build/verify validates every original input RNG variate,
then every actual p1/p2/y double against original CUDA-derived CPU code, bit-exact.
check.py independently checks every intermediate field via NumPy's different FFT
algorithm and an independent full3-D transform, per-stage DC and Parseval, final
checksum identity, finite/shape/count/hash and actual original checksum formatting.
No generic transform library is linked into production. NumPy is validation only.
Since source has no tolerance, independent full comparisons use the runbook
default abs<=1e-3*max(1,abs(expected)); actual maximum errors are reported.
Source-CPU comparison is exact. Small direct-sum fixtures use strict abs1e-9.

```
python3 emit_source.py /owned/build/source_cuda.h /owned/build/source-audit.json
g++ -std=c++17 -O3 -fno-tree-vectorize -fno-tree-slp-vectorize \
  -ffp-contract=off -I/owned/build verify.cpp -o /owned/build/verify
/owned/build/verify [absolute-standard-evidence-directory]
python3 check.py cli /absolute/main
python3 check.py standard /absolute-standard-evidence-directory
```

Local CMake `-DZMDDFT_BUILD_TESTS=ON` builds main+accuracy and generates the
source oracle from read-only primary sources. Main alone needs only a host C++
compiler. Private gates.sh/run-standard.sh record exact commands/logs/managed
session/PIDs/freeze hashes/real exit statuses. Standard PASS requires actual
original native exit0 AND full source/independent validation exit0. No GPU/FMA/
compiler-bit-equivalence across other devices is claimed; seeded distribution
exact reproducibility uses the audited host C++ standard library.
