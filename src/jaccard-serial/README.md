# Jaccard source-faithful scalar FP32 port

Derived from NVIDIA2019 Apache-2.0 CUDA source; see `LICENSE.source`. No OMP
implementation exists. All default-build helpers are owned and standalone.

```
make
make run                         # ./main 1024 512 1000
cmake -S . -B /owned/build -DCMAKE_BUILD_TYPE=Release
cmake --build /owned/build
```

The original generates a rectangular dense matrix using `srand(2)` and
row-major `rand()%10`, then compresses NONZERO entries to sorted CSR, retaining
their real0..9 values. Both weighted and unweighted passes execute all1000
physical repetitions with NO warmup. This is an EDGE-list operator, not a
full pair matrix or triangle. Neighbor columns must index valid rows and the
e-sized weight array. Source-undefined zero-edge launch, columns beyond rows,
feature-index beyond e, and signed-index/launch overflow are explicitly rejected;
valid original1024x512 remains unchanged. The conservative dense-size ceiling
`(INT_MAX-255)/2` also keeps the terminating scalar signed grid-stride increment
defined, not only launch rounding; source-unsafe giant domains are not executed.
Repeat accepts positive INT_MAX.

Each repetition performs source fill of feature weights, separate intersection
zero fill, row volumes, optimized sorted two-pointer intersections, then final
scores. Weighted feature k is FP32 `(k+1)/e`, indexed by COLUMN, not edge value.
Unweighted feature weight is1. Source row volume uses the16-lane shuffle-up
prefix DAG (snapshot levels1/2/4/8, carry from lane15 across chunks, padded
invalid lanes included). Intersections retain source ascending merge order,
ref/current tie choice, x==0 local sum and conditional +0-based atomic update.
All source logical block/lane groups and stride guards are enumerated. There
is no new template framework, SIMD, concurrency, production set library,
intersection cache or reuse across repetitions. Separate kernel TU and actual
stage counters ensure physical calls rather than an analytic repetition shortcut.
FP contraction is disabled, not precision upgraded.

Final source arithmetic is exactly
`(float(0.46)*csrVal[j])*(Wi/(Ws-Wi))`. Real matrix values are NOT converted to
binary in this scaling. Thus final scores need not be symmetric or <=1; only
the underlying neighborhood ratio is symmetric, and a self pair yields gamma
times its original edge value (up to source FP32 rounding). Independent set
membership is appropriate for neighborhood support only, not a replacement
metric for real input. Controlled zero-union final-stage0/0 remains NaN, positive
numerator/zero remains Inf; no clamp, epsilon or alternative metric is inserted.

Source normal native mode has NO numerical PASS/check at all: dimensions and
two timing lines only. This behavior is retained; stage/capture receipts add
truthful observation, never a fake native PASS. Source DEBUG4x4 example and its
six-output sum-absolute-error1e-5 check remain, including original print-only
failure status. Supplemental full checkers return nonzero for failures.

`source_cpu.cpp` never calls production. It evaluates the16-lane FP32 scan DAG
using separate level history and uses the source's inactive binary-search
intersection kernel as a mathematically equivalent CPU oracle in the same
ascending feature order. It does NOT activate that unused kernel as an extra
timed family. `check.cpp` checks every captured dense/CSR/fill/work/intersection/
sum/final output field in BOTH modes, requires finite bitwise sourceCPU equality,
and independently derives LD weighted-set statistics and value-scaled scores
from dense membership bitsets; unweighted intersection/union uses plain scalar
bit counting, no intrinsics. Original real CSR values stay in the operator.
Full independent glibc recurrence and literal source rand replay check all
actual input draws; this is host-libc-specific, not cross-libc portability.

Supplemental LD fields use a strict absolute1e-5, without widening the original
DEBUG threshold; source native DEBUG still checks its original summed error.
Full-shape preflight passes at both modes: weighted maximum score error
3.47478543644e-6, unweighted4.08767948489e-7, source all captured bits exact.
No blanket ideal-precision claim: source FP32 errors are reported separately.
Fixtures include directed asymmetry, original value scaling, identity/symmetry
after undoing value scale, empty rows, prefix chunk/lane tails, repeated full
pipeline execution, and literal final-stage singular behavior.

`JACCARD_CAPTURE=/owned/path` records ALL actual fields. Only the last actual
fill is shadow-copied before its buffer becomes final scores; that tiny
observer-only memcpy is inside the original outer timing interval and is
reported as observation overhead, not subtracted/faked. Evidence I/O and
verification stay OUTSIDE timing. Real steady_clock measurements cover all
original fills/reset/row/intersection/final work. Captures never feed production;
identical preflight/native/CMake/source snapshots reuse files ONLY after whole
actual byte comparison. No sampling or regenerated expected data replaces them.
Home evidence/build forecast<60MB, budget<=200MB; no/tmp allocation needed.

GPU unavailable: CUDA read-only audit only. Its full-warp sync mask with width16
groups/differing row lengths is not a promised defined GPU execution schedule;
scalar projection preserves the intended explicit width16 operator DAG, not
undefined-mask GPU bitparity or performance. Whole source manual stage audit is
the cross-model evidence, not a fabricated GPU run.

Standalone and parent `add_subdirectory` CMake are tested. Repository global
discovery currently lists cuda/hip/sycl/omp only, not serial; the private parent
harness includes ONLY this owned subdirectory. No global build-system edit or
other benchmark/FRNA semantic read is needed or claimed as repository-wide
serial integration.

```
python3 source_audit.py
g++ -std=c++17 -O3 -ffp-contract=off check.cpp source_cpu.cpp -o /owned/check
/owned/check /owned/capture/1024_512 1024 512
python3 check_receipt.py native /owned/native.log 1000 1024 512
```

Private logs hold all real exits, onceguards, source/binary/artifact SHA256,
full-shape PREflight1 (NOT original1000), bounded/fullartifact SAN, both CMake
contexts, fault controls, source limits and original lifecycle disposition.
At roughly20minutes of a remaining long original with other gates closed,
worker checkpoints exact IDs and requests root solemonitor; never kills,
reduces, restarts or self-assigns. Root alone reviews/commits/pushes AFTER actual
verification; original1000 is not claimed complete until its real receipts.
