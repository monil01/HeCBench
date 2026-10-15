# LCI, plain host serial

`make && make run` builds with g++17 and executes original `./main` (NO args).
Standalone CMake: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`,
`cmake --build build`, then `build/main`. `make accuracy && ./accuracy`
runs bounded independent math/source/RNG fixtures. No external data,
GSL runtime, MPI, OpenMP, GPU dependency, authored SIMD/concurrency/templates.

## Source contract and explicit undefined-behavior repair

Read-only sources: `../lci-omp/{main.cpp,kernels.h,Makefile}` and
`../lci-cuda/{main.cu,kernels.h,tables.h,Makefile}`. Repository overview credits
Landau Collisional Integral (vskokov/Landau_Collisional_Integral). Existing
serial scalar coverage was already complete: all64 l lanes, not just lane0.
Production arithmetic tokens outside alpha are unchanged from OMP minus its
pragmas; no replacement collision operator or generic integrator is used.

This benchmark evaluates a nonlinear FP64 RHS on newly randomized independent
inputs. It does NOT advance c by integrating an ODE. L_max64; c[64]=0 is a
read-only truncation used by l63. l0 computes temperature derivative. l1 has
the literal special C(1) term; remaining l use C(l)*c[l-1]. The B_bar term
does NOT multiply c[l] in source: this surprising source expression is
preserved, including nonzero anisotropic RHS for isotropic input. All B/U/C,
pi/zeta constants, double sum order m then n, triangle filter, n-sum pow,
normalizations and grouping are retained.

IMPORTANT P1: original alpha(l) indexes (2l-1)!! and l! tables of lengths298
and171. Omega needs alpha through189 at the original L_max64; alpha150 already
reads out of bounds. ASan confirms a FIRST-CALL global-buffer-overflow at
double_fact_table[299]. The old serial checkpoint's40nonfinite outputs and
CHECK COMPLETE were not valid accuracy evidence. No meaningful exact output
exists for those undefined reads; do not call new finite outputs a GPU match.

Every defined original alpha quotient through149 remains bit-identical.
ONLY previously undefined alpha150..189 is completed from the last defined
quotient using alpha(k)=alpha(k-1)*(2k-1)/k. This is exactly the same
factorial-ratio mathematics, in SOURCE DOUBLE precision, recomputed on every
evaluation, NOT cached, not enlarged-factorial overflow, not double/long-double
precision upgrading or a changed sum/force law. All original numeric table
literals remain unchanged. Exact source CPU comparison covers the original
defined prefix l0..23 (24outputs/call), and the explicitly completed source
interpretation covers all64. There is no claim of reproducing undefined
outputs for l24..63. Independent Gaunt quadrature checks all coefficients
and all actual outputs, including the repaired portion.

The input initializer is unchanged std::mt19937(seed),63 uniform[-6,6]
anisotropy draws followed by one temperature[.1,.9] draw. Initial seed64;
reinitialize with ++seed after EVERY kernel call, including last. Original
floating loop `t=.1+.1; t<=200; t+=.1` executes **1999 physical calls**, NO
warmup. Final regenerated input has seed2063. No integer-time replacement,
shorter work, reordering or final RNG elision. Separate kernel/capture TUs,
no LTO keep calls and final input live. Kernel-only steady-clock timers and
original FP32 nanosecond accumulation/reporting are retained.

Original GPU/OMP source has no native numerical validator or tolerance.
Existing serial checksum/nonfinite/CHECK COMPLETE lines retained. All-call
nonfinite guard now rejects with exit2, invalid CLI/allocation/evidence errors
exit1. Source has no meaningful arguments; extra args now rejected. Native
checksum/finite success is NOT itself independent mathematical verification.
Original unused n[64] slot initialized0 but not used as a kernel output.

## Independent verification and full actual evidence

`accuracy` uses NO production helper for its independent oracle. It generates
192-point Gauss-Legendre nodes/weights in long double and Legendre polynomial
recurrences: f(x)=sum(n=1..63)c[n]P_(2n)(x). The nonlinear source Sum_Omega(l)
equals (4l+1)/2 times integral P_(2l)f²; the Sum_NL scalar energy equals
integral f²/2. Integrand degree<=378, while this quadrature integrates through
degree383. All250047(l,m,n)triples are separately checked against triple
Legendre integrals (including triangle zeros/symmetry). Alpha is checked
against independent central-binomial product C(2l,l)/2^l; original tables
checked against integer-factorial/double-factorial recurrences. Analytic
isotropic RHS fixtures include RHS1=-22/(7t), RHS2=-100/(231t), catching the
source's literal streaming quirks. Sparse/edge/zero-temperature/alternating
fixtures, truncation-write sentinel, all-lane and floating-time checks added.
Independent explicit MT19937 integer recurrence has known seed5489 vectors;
two-draw canonical conversion independently checks production inputs/seeds.

The source has no accuracy tolerance, so the runbook's fixed criterion is
used: abs(actual-expected)<=1e-3*max(1,abs(expected)), with explicit finiteness.
Coefficient/orthogonality fixtures use tighter bounds, never looser. Original
source-copy FP64 control in reference.cpp is a separate TU, no production
calls; its ONLY source deviation is the SAME documented alpha P1 completion.
That completion is checked by the genuinely independent quadrature, not
treated as an independent oracle merely because copied code runs twice.
No GPU available: read-only OMP/CUDA source audit, NOT GPU-execution agreement.

`LCI_CAPTURE=/owned/file.bin ./main` exclusively creates complete actual
evidence, outside each kernel timer. `LCI_COMPARE` executes all work and byte
compares every record against existing evidence; mutually exclusive. Header:
native uint32 magic0x4c434931,64,1999,version1. Each call: uint32seed, FP64time,
65 FP64inputs,64 FP64outputs. Footer: uint32finalseed,65 final FP64inputs.
**2,087,496 bytes**, every call/field, no sampling, hashes-only acceptance,
last-call-only check or duplicate CMake capture. I/O/cache influence outside
timing disclosed; these are host evidence, not GPU-comparable performance.

`./accuracy actual.bin` reconstructs EVERY seed/time/input bit, source replays
every RHS call and independently projects every actual output. Optional
`./accuracy actual.bin output.csv` also checks ALL original DUMP rows byte
for byte at original `%.5e` formatting: one initial row then1999first-four-RHS
rows. Make `DUMP=yes` / CMake `-DDUMP=ON` preserves that feature; CSV now uses
exclusive creation to avoid overwriting existing user output (P1). Clean no
longer deletes CSV. Verification-only quadrature basis reuse is not a cache
of production results; production still recomputes all physical source work.
