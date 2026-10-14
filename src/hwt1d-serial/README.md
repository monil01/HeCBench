# HWT1D scalar reference

`make run` preserves `./main 8388608 100`: all23 levels in9/9/5-level source
stages for every physical iteration. No warmup or cached transform is introduced.
Every iteration retains its full temporary allocation/copy, stage/partial and
host-buffer merges, original input restoration and free, inside source timing.
Seed2 and `rand()%10`, original first-stage FP32 `1.f/sqrtf(N)` normalization,
the literal approximate0.7071f coefficient and source absolute0.1 verification
against the unchanged original host reference are retained. PASS/FAIL/return0
semantics are unchanged; no claim of bit-exact GPU `rsqrtf` is made.

All logical teams load both halves of their512-float shared array before reads.
Each stage snapshots every active lane's old pair, then writes every average
and detail before the next stage. All256 maximum lanes, partial outputs and
untouched initialized workspace are preserved. No runtime/index stub, generic
host-reference-as-production, new template framework, authored SIMD/concurrency,
precision widening, changed tolerance, convergence or reduced work.

Safety/P1: positive integer counts and source2^23 maximum, checked allocation and
diagnostic I/O. Plain unsigned next-power helper includes the source's omitted
16-bit propagation; canonical8388608 is unchanged. The length1 no-stage case is
defined as identity instead of zero output (original standard seed's first sample
is0). No other numerical equations are corrected toward ideal Haar constants.

`make check` compares all coefficients/partial storage/input restoration against
a separate global-array FP32 tree, plus independently derived dyadic-prefix
closed forms, ideal Haar bounds, inverse reconstruction and normalized energy.
The production coefficient is approximate; orthonormal ideal Haar is a separate
mathematical check, not substituted into the timed transform.

`HWT_SERIAL_DUMP=/absolute/prefix` writes raw FP32 `.input.bin`,`.out.bin`,
`.partial.bin`,`.host_stage.bin` after timing and BEFORE host-reference mutation,
then `.gold.bin`. Dimensions/repetitions are the supplied CLI values after roundup.
Original AMD license is retained in main/header; no accelerator runtime is needed.
