nbnxm serial reference
======================

Build with `make`, plain g++ C++17. `make run` preserves the CUDA Makefile's
`./main 10000`. `make contract` preserves benchmarks.yaml's `./main 100`,
with its300-second timeout expectation. `make smoke` separately uses repeat1;
it is not proof of either standard workload. CLI requires one positive repeat
count and retains the original usage/timing labels. No standard dimensions or
arguments are reduced.

All data is generated exactly as in main.cu, with no seed or external files:
204808 atoms,3199 active superclusters,56881 CJ4 entries,4806 SCI entries,
19205 exclusion entries,45 shifts and1024 type coefficients. Each atom is
(1,.5,.25,.125), initial force/shift/shift-force is(1,.5,.25), types alternate
0/1, LJ table is(.5,.25), SCI shift0/start8*i/end8*i+7, CJ4 cluster IDsid..id+3,
both interaction masks0 and exclusion index0; exclusion entries all7. First
phase has one no-shift warm-up before timing. All original arrays are reset
before the timed shift-enabled phase. Only3199 of4806 SCI entries are launched,
matching grid_z. Shift0 is noncentral; central shift index22.

Source masks are all zero, so the correct standard force arrays stay unchanged.
That analytical invariant is checked for every atom and shift vector after both
timed phases. The kernel is not replaced with an empty loop or early block skip:
it still preloads shifted coordinates/charges/types, scans masks and executes
the complete I-force reductions and enabled shift-force accumulation. The full
active branch includes split masks, exclusions, same-cluster central self
filtering, cutoff, minimum-distance clamp, type-specific LJ, rational PME
correction, Coulomb force, J/I buffer accumulation, both reduction trees and
shift-force updates. No source stage is silently omitted.

Host structs replace CUDA/gmx vector templates. Public coordinates, forces, coefficients and
per-call outputs remain float32. To repair the retained dense-LJ cancellation
failure against the unchanged analytic force bound, internal shifted geometry,
radial factors, force products, register buffers and global scratch use double.
Original float32 coefficient values, pair equations, masks, type indices, cutoff
and clamp VALUES, reduction grouping and every physical call are retained.
Higher-precision predicate evaluation need not have the same rounded branch bits.
Each call starts from its public FP32 force input and publishes FP32 output;
there is no wider state retained between calls. Explicit std::fma is used at
polynomial/norm/LJ/Coulomb multiply-adds, with implicit contraction/fast math
disabled. The public float pme_correction helper keeps its previous arithmetic.
Original finite-FP32/source outcomes remain historical diagnostics; this accuracy
repair does not claim original GPU bit identity or concurrent atomic ordering.

Each repeated complete kernel call is measured with steady_clock. Driver input
allocation, initialization/reset, warm-up, invariant checking and DEBUG checksum
I/O are outside timing. Internal precision scratch allocation, computation and
FP32 publication are inside each timed kernel call and included in its cost. Source float-microsecond formatting is retained. Kernels live
in a separate compilation unit without default LTO. HOST_FLAGS= disables optional
native host ISA selection; CMake builds generic instructions. No threads, OpenMP,
explicit SIMD, GPU runtime or vendor math libraries are needed.

`make check` uses separately named active fixtures, not changes to standard data.
An independent double direct-pair oracle uses analytic erf/exponential Ewald
forces instead of the source rational polynomial and does not use thread buffers
or the kernel's force reductions.30 regression cases cover PME approximation, masks
(including bit31), exclusions, type coefficients, central self interactions,
strict cutoff/clamp, shift/no-shift, repeated accumulation and multiple blocks.
Isolated LJ/Coulomb/excluded-Coulomb/combined pairs also match finite differences
of the radial energy. Tolerance is1e-3*max(1,abs(reference)), as specified by the
runbook when the source has no accuracy check/tolerance. Standard invariants are
exact, not tolerance-based. The original benchmark prints no PASS; none added
to normal timing output.

The original dense central LJ fixture at~0.03 separation remains in the
regression suite with both shift settings, alongside the previous Coulomb-only
and isolated-pair cases. Its historical FP32 cancellation failures and source
contraction diagnostics are preserved. No failure is removed or accepted by a
larger tolerance. Double intermediates address this measured accuracy defect;
all outputs still require the unchanged analytic bound. GPU parity remains
unclaimed.

`python3 -B cross_verify.py` attempts an existing src/nbnxm-cuda/main read-only,
with driver/device preflight and YAML100 arguments if executable. It does not
build, clean or alter another model directory or record a coverage database.
Exit2 means unavailable, never comparison success. No CUDA binary exists here.
Timing-only stdout matching would not establish active force accuracy; the
separate active/analytical checks above are the accuracy evidence.

Modified GROMACS-derived translation; original attribution in COPYRIGHT and
LGPL-2.1 text in COPYING.LGPL. All benchmark-specific evidence and limitations
are recorded in the owned per-port manifest and checkpoint.
