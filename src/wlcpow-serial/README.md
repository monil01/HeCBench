# WLCPOW serial reference

`make && make run` executes the original `./main 1000`: 1,000,000 active
atoms, one extra read-only ghost atom, 2,000,001 initialized bond records,
33 parameter types, 7,813 logical teams of 128 lanes and 1,000 physical
force calls. No warmup, force reset, precomputed/cached force or shortened
workload is introduced. CMake builds the same `main` target.

The production implementation is the complete OpenMP force expression body
with all logical lanes and teams made explicit. All eight shared parameter
tables are loaded completely before any lane executes. Each particle's
directed bonds accumulate in source order in FP64 after the authorized
2026-10-22 precision repair. Each call adds its FP64 increment to the existing
FP64 force arrays; the public input/output types are unchanged. Final checksums retain the original
FP64 left-to-right reduction over all 1,000,001 atoms. All initialization,
MT19937 seed 19937, distribution calls and unused array suffixes are retained.

Important source conventions retained, not corrected as physics assumptions:

- Bond lookup is `bonds[i+p*padding]`, with native padding 1; it is overlapping
  directed adjacency, not a conventional packed per-atom neighbor list.
- Periodic displacement applies **one** shift, including the original half
  ties. It is not a general modulo/nearest-image routine.
- The WLC/power law retains the exact `0.433f` coefficient, per-bond
  double-to-float effective rest-length conversion, and the original `.99`/
  `.01` branch thresholds with float clamp assignments. Radius, potential,
  normalization, tensor application, pair forces and particle sums now use
  FP64. Displacement/velocity differences and TEA Gaussian draws retain their
  original FP32 evaluation. Random `r0` is below 1 and can
  yield negative coefficients. No physical positivity constraint is added.
- The 3x3 TEA Gaussian matrix is keyed by velocity-speed float bits, not a
  changing simulation RNG. The same noise is recomputed each call. OMP
  `sinf` argument formation is retained; CUDA uses `sinpif` instead, so this
  port does not assert GPU bitwise equivalence or independent time noise.

Portability fixes: bit-preserving `memcpy` replaces strict-aliasing reads;
explicit uint32 TEA wrap and bit-preserving signed-word conversions replace
implementation-defined casts. Ordinary round loops replace source recursive
templates. Arrays use typed RAII storage. Invalid repeats and nonfinite
forces exit nonzero; normal source stdout and timer boundaries are retained.
Zero-distance bonds remain singular, as in the original (tested explicitly).

## Verification

`make accuracy source-main`; `./accuracy --fixtures` covers tails, empty
rows, all types, maximum 32 bonds, nonunit padding, grid strides, shared-table
loads, multiple accumulations, singularity, reciprocal pairs and independently
derived TEA/Gaussian, force tensor, piecewise potential-gradient and drag math.
`source-main` is a separate original OMP per-atom CPU body with its own copied
helpers, not a second call to the production kernel. Source GPLv3 LICENSE
and provenance are retained. No accelerator execution was available; CUDA
evidence is a read-only source audit only.

`./accuracy --full` generates authentic full inputs, checks every distribution
draw against an independent integer MT recurrence/mapping and all 625 final
engine state words, compares all 3,000,003 forces bitwise to the source CPU,
and independently evaluates all bond forces in long double. Native source
has no numerical tolerance. The runbook criterion remains
`abs(actual-ideal)<=1e-3*max(1,abs(ideal))`. The authentic FP32 source fails
that ideal-math criterion on 438/3,000,000 fields (worst scaled error about
0.01194). Those before-repair failures and all sixteen failed FP32 baseline/
stability candidates remain preserved. The user subsequently authorized the
explicit FP64 force-intermediate/accumulation repair; the independent physical
oracle and the acceptance bound are unchanged. This is a documented precision
correction, not original FP32/GPU bit identity. No new verification result is
claimed by this source change alone; fresh bounded evidence must establish it.
`--full` still exits 2 whenever its independent physical checks fail.

Optional `WLCPOW_STATE_DUMP=/owned/path/prefix ./main 1000` writes exact inputs,
forces and serialized RNG state before/after the native timer. It does not
change RNG draws or timed workload. `./accuracy --state prefix 1000` checks
every serialized byte against authentic inputs, a separate source-CPU pass,
and actual repeated source calls in order. The old FP32-increment dyadic
multiplication shortcut is no longer valid with FP64 increments and has been
removed. Under the current verification campaign every native/source/math
process remains limited to 30 seconds; original Make1000 defaults are retained.
Fresh verification can use repeat1 and live full-value comparisons without
retaining giant state files.

Private logs contain actual build/native/CLI/SAN/CMake exits, source token
audit, freeze hashes, numerical limitations and coordinator handoff status.
