# Multi-head attention serial reference

Original recipe: `./main 100000`, four beams,16 heads,256 features/head,
nine timesteps. All 100000 physical calls execute the literal scalar form of
the OMP source: staged query copy, FP32 left-fold query/key dot products,
source scale, max initialized to `-1e-20f`, clamp below-64, denominator expf
sum, a second expf to normalize logits, and FP32 weighted value sums.
The native source CPU reference is separately owned and separately compiled;
it is not a call to production. Native absolute1e-3 is unchanged.

The inherited serial tiny recipe, self-reference, changed max initializer,
omitted stages and changed tolerance have been repaired. No logits/input/output
cache, authored SIMD, threads, templates or reduced repetitions. OMP reductions
have unspecified grouping; ascending scalar loops select a defined canonical
single-thread order, not GPU implementation/bit-order parity. Source buffers
are fixed512float arrays; source VLA storage is represented by fixed arrays
with checked dim+steps<=512. Default dimensions are unchanged. The prior custom
CLI `repeat beams heads dimension steps` remains supported inside source buffer
and signed-index bounds. Invalid input/allocation/capture/nonfinite errors fail.
Production kernel is an opaque separate translation unit without LTO, vectorizers,
fast math or contraction. An actual call counter increments inside each timed
call, introducing minor timing overhead. CPU performance is not GPU timing.

`make`, `make run`, `make check` use only a host C++17 GNU compiler. Standalone
and parent CMake expose attentionMultiHead-serial/attentionMultiHead-accuracy.
`MHA_CAPTURE=/absolute/new/file ./main ...` exclusively writes every actual
q/k/v input, both final production/source-CPU outputs and shape/call count.
Evidence is lossless native-endian binary32, capped at100MB without reducing
ordinary workloads. Capturing happens after the original timed loop. It is the
final state, not a claim of retaining100000 intermediate output histories.
`./accuracy capture-file` checks every field. No expected data are regenerated
as evidence; all captured values come from actual program buffers.

Independent mathematics uses long-double query/key dot products and clipped
normalized exponentials, then independent weighted sums/convex-hull checks on
every actual output. It uses the source absolute1e-3, never a wider criterion.
The original max initializer and clipping are intentional source semantics:
very negative logits can all become-64 and yield uniform weights, unlike
unclipped ideal softmax. A negative-logit fixture explicitly demonstrates this
limit; no claim that source clipping is universally ideal attention. Zero logits,
constant values, signed/asymmetric multi-beam fixtures and boundary dimensions
are tested. Source FP32 replay is also checked bit-exact separately from math.

All input bits and draws are checked with an independently implemented31-word
GNU libc additive RNG and integer round-nearest/even conversion matching the
original `rand()/(float)RAND_MAX`. This is qualified to the current glibc/IEEE
binary32 environment, not a cross-standard-library RNG-bit guarantee. Independent
long-double math exists only in verification, not production precision.

Private lifecycle evidence records original full Make/CMake runs, sanitizer
fixtures/full actual-data checks, CLI/fault/corruption guards and frozen hashes.
No measured GPU run is claimed. Modified2026-10-15 from read-only OMP/CUDA
sources; repository BSD license retained in LICENSE.
