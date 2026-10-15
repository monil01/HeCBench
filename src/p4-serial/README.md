# P4 scalar source reference

Original `make run` is `./main 10000`, with no warmups. The actual source
parameters produce feature216x248=53568 teams,6 anchor lanes,3 classes,7 box
values and2 direction bins. All321408 anchors run on EACH of10000 physical
kernel calls (3,214,080,000 anchor visits). No NMS/detector stage is invented:
the original benchmark performs postprocessing only; unused parameters remain
unchanged in the exact original `params.h` copy.

## Mutation and reset: source transfer is essential

The original kernel mutates its device `box_input` in place. But the ORIGINAL
OpenMP driver executes `target update to(box_input)` before EVERY call and
the CUDA driver executes `cudaMemcpy(d_box_input,h_box_input,...)` before EVERY
call. Host random box seeds remain unchanged during accelerator iterations.
This is not a cumulative-call benchmark. The serial driver therefore keeps
separate seed/work buffers and copies seed->work before every kernel timing,
exactly the source transfer/reset contract. Only the object counter resets0;
output arrays are not artificially cleared. The final original CPU `verify`
mutates the host seed ONCE after all physical calls. All three views (original
seed, final work, host after verify) are independently saved/checked.

Directly calling the mutating kernel repeatedly WITHOUT the driver transfer
does overflow: the five-call diagnostic has12 nonfinite box fields. That
characterization is preserved, not 'fixed' with clamps or substituted data.
Original CPU-only OpenMP fallback aliasing does not model the explicit original
accelerator host/device transfer contract; CUDA confirms the fresh-work reset.

## Source algorithm / arithmetic

`kernel.cpp` retains literal original OpenMP arithmetic, source loop order,
sigmoid/strict class argmax (first class wins ties), inclusive score threshold,
grid offsets, anchor diagonal and bottom-height indexing,7 in-place box decodes,
direction tie->bin1, source pi/epsilon/floor yaw expression, and9-field output.
The atomic capture becomes ordinary increment in canonical location-major /
anchor-minor order. This differs only from nondeterministic accelerator slot
ordering; record box-offset IDs identify every record. Every original team
and lane executes, and there is no shared-memory barrier in this kernel.

Source default `-O3 -ffast-math` is PRESERVED in Make/CMake; no fast-math removal
or FP64 production workaround. Automatic loop/SLP SIMD is disabled and there
are no authored SIMD intrinsics, templates, threads, offload, library detector,
cache or skipped repetitions. Kernel and driver are separate objects without
LTO, preventing whole-call caching/hoisting from erasing physical repetitions.
All random draws retain `srand(123)` and source `rand()/(float)RAND_MAX` order:
classes, then box seeds, then directions. No external data is needed.

`params.h` and `reference.h` are byte-identical owned copies of original CUDA
headers including licenses. The source verifier/output labels and1e-6 score /
1e-3 geometry comparisons are unchanged. Invalid/nonpositive/overflowing
repeat arguments now fail safely. Successful native output remains its timing
line, selected maximum record comparison, and PASS/FAIL.

## Verification strength and source quality limitations

Original `verify` only compares one maximum-score-associated box; it can miss
NaNs (`fabsf(NaN)>tol` is false), does not fail a missing matching candidate,
and is unsafe at zero selected records. Native inputs here have logits[0,1]
and threshold0.1, so all321408 records are selected and finite. Native PASS
alone is NOT accepted as full accuracy evidence. External validation checks
all actual inputs, scores, every9-field record, all decoded boxes and counters,
including raw finite checks outside fast-math, before declaring standard PASS.

`source_cpu.cpp` runs the original `reference` implementation with original
fast-math flags and exact RNG expressions; this is source comparison, NOT
independent math or actual accelerator execution. Since each original call
gets identical input, one full source reference supplies expected values for
all selected actual snapshots; production still physically runs10000 calls.
Every actual counter and snapshots1,2,5000,10000 are checked.

`math_oracle.cpp` is a separate strict wide oracle, never calls production or
source reference. It uses stable sigmoid, barycentric grid coordinates, hypot,
generic axis transforms, wide exp, independently constructed angle remainder,
and explicit source angle ADD/SUBTRACT/quotient FP32 stage quantization at
boundaries. Math/accuracy driver compile strict, production/source-control
compile source fast-math; test linking preserves source fast-math runtime FTZ
mode. Source score quantization can tie different raw logits; mathematical
class acceptance uses the ORIGINAL1e-6 score bound, exact source class ordering
still required for all actual records. Original1e-3 geometry bound unchanged.

104 finite fixtures cover all6 anchor families, grid shapes/corners, class and
direction ties, inclusive/ULP-adjacent score thresholds, rejected outputs left
untouched, negative/positive logits, sigmoid saturation, and yaw zero/period/
adjacent-float boundaries. Extreme exp overflow/underflow, infinite-angle NaN
and large-angle precision loss are separately characterized/source-compared,
NOT labeled finite physical accuracy. No clamp/reset/precision/tolerance change
is introduced to hide those source-domain limitations.

`P4_EVIDENCE_DIR` optionally saves full original inputs, decoded work/host state,
all final records/scores, every repetition counter and complete selected-call
snapshots. Snapshot copies and all evidence I/O occur AFTER each kernel timing;
input transfer/reset remains BEFORE timing, exactly original. No independent
math/ref computation is inside production timed kernel. CMake optional
`P4_BUILD_TESTS=ON` builds accuracy. SAN covers fixtures and actual full-shape
three-call driver runs, NOT falsely claimed full10000SAN. Durable fullstandard
receipts/hashes/audit/manifest/checkpoint live in private benchmark logs. Root
reviews/commits; no global tracking/staging/commits or nonserial edits by worker.
