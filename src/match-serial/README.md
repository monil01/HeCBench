# MATCH plain-host reference

Build with make or standalone CMake (g++17, no accelerator runtime).
The ORIGINAL standard remains ./main100, invoked by make run:
16384 points per set,128 dimensions,100 REAL repeats of EACH of10 algorithms,
plus the original scalar CPU baseline once. This can take several hours on
a single CPU core. Do not reduce the standard or duplicate a live run.

All27 original omp_get_* calls were active in nine compiled main sections,
not unused/test code. The old zero-only stub omitted teams, lanes and shared
memory synchronization. Each variant now has explicit plain host phase loops:
scalar tile, padded tile, scalar-four-field loads, register tiling, local
partition maxima, swizzled first tiles, two-query register tiles, reduced
logical lane counts and segmented prefetch/commit pipeline all remain.
Every candidate dot recomputes all128 FP32 components on EVERY repeat.
There are no threads, authored SIMD, generic replacement matrix kernels,
reduced loops or cross-repeat product caches.

Default libc rand state and4,194,304 interleaved draws remain unchanged.
Normalization is the SOURCE sum-based sqrt(128)/sum scheme, not a substituted
L2 normalization. No external data is required. Float4 storage is a plain
four-scalar struct; memcpy loads and typed reduction arrays remove host
strict-alias/object-lifetime hazards while retaining operation order.

The original zero score floor, strict > comparisons and partition tie
priority are preserved. On zero/all-negative fixtures algorithms return
index-1, while the original CPU helper leaves its preexisting index untouched;
native generated inputs are positive. No tolerance is widened.
Native incorrect-match counts remain visible; nonzero counts return failure.
GPU timing labels are renamed serial, and times use actual milliseconds
(the old count()*1000 label was not a millisecond conversion).

Optional MATCH_AUDIT_DIR writes genuine point/score/index snapshots OUTSIDE
timed regions, without changing stdout or computed values. The directory
must exist; write errors fail. It is for validation, not a production cache.
Internal helpers' point counts must be positive multiples of32; the native
driver always supplies the ORIGINAL16384. Smaller helper calls are private
mathematical/sanitizer fixtures, not alternate native standards.

Evidence and the exact live original-standard handoff:
.porting-state/porting_logs/match-serial/manifest.json and checkpoint.
Full-shape sourceCPU bitwise checks and independent all-pairs mathematical
matching are separate from final100-repeat completion. GPU runtime was
unavailable; no GPU numerical comparison is claimed.

The original100-repeat standard has completed:all ten variants report zero
incorrect matches and all24 complete native input/score/index artifacts are
bit-identical to the full-source CPU evidence. The frozen production image
is unchanged. Independent wide arithmetic evaluated every268,435,456 actual
candidate pair/all34,359,738,368 component products. All16,384 measured best
indices agree; maximum source score error is7.975e-7. Derived FP32 enclosures
certify a unique winner for16,343 queries;41 conservative enclosures overlap,
so a universal rigorous exact-real ranking proof is not claimed for those.
The known/sanitized fixture suite covers9,750 cases/checks,including the
source zero/negative/tie policies. CMake/sanitizer runs are supplementary
bounded cases,not another full100-repeat run.
