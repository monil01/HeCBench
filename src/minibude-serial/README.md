# MiniBUDE plain serial reference

Derived from the original University of Bristol OMP/CUDA MiniBUDE sources;
see LICENSE.txt. Modified files restore every logical team/lane and cooperative
forcefield-load barrier, add safe partial-tile/PPWI guards, strict input checks,
and optional untimed complete energy evidence. No energy expression/precision,
ligand/protein accumulation order, forcefield, pose data or repeats changed.

```
sh recover_data.sh
make
make run
make accuracy
./accuracy
./accuracy --deck data/bm1 /path/to/owned/source-energies.bin
./accuracy --deck-fixtures data/bm2
```

The original Make command is retained exactly:
`./main --deck ../minibude-sycl/data/bm1 --wgsize 256 --iterations 100`.
When that original nonserial sibling is absent, only this known legacy path is
resolved to the authentic MD5-verified local `data/bm1`; unrelated custom missing
decks still fail. Default deck is also local. Recovery writes no nonserial paths.
DVC source pointer: `../minibude-sycl/data.tar.gz.dvc`, MD5
`36c4cec49b8fc9aeaacf7243d74f3ac0`, 1489083 bytes, containing authentic BM1/BM2.

BM1: 65536 poses,26 ligand atoms,938 protein atoms,34 forcefield types. One
warmup +100 full physical timed calls: every pose evaluates every atom pair.
NUM_TD_PER_THREAD/DEFAULT_PPWI remains a compile-time positive pose-group size;
the default1 is unchanged. Tests cover1/2/4/8/16 and partial final tiles. The
original fixed64-type OMP shared-array bound is now checked, not overrun.

CMake requires only a host C++17 compiler. Build outside this source directory
into an owned build folder, then run CTest. Native main and source-derived CPU
control are separate translation units; no production reference-result cache,
threads/SIMD/offload/new templates or altered arithmetic. The existing source
binary-reader template is retained with complete-record/read safety checks.

`MINIBUDE_ENERGY_DUMP=/path/to/owned/prefix` writes every warmup/final FP32 pose
energy to `.warmup.bin` and `.final.bin`, outside the original timed region.
Inputs are read-only; each call recomputes the same deterministic energies with
no RNG. No physical repeats are removed. `source_cpu.cpp` is original OMP
numeric code with independent flat workitem visitation and direct FF reads,
plus the same explicit tail safety policy. Test-only independent math uses
sequential Rx/Ry/Rz and separately formulated piecewise steric/charge/desolvation
potentials in long double, never for production. Full source comparison is
bitwise; math uses the runbook fixed1e-3*max(1,abs(math)) fallback.

The source's printed metric `abs(reference-energy)/reference` has a signed
denominator and no executable acceptance threshold; the comment about2decimal
places is not a coded tolerance. Both that metric and the |both|<1 skip remain.
Negative reference values can hide discrepancies, so native output alone is NOT
an accuracy claim. Separate exact source/math checks supply actual evidence.
Nonfinite values and malformed inputs now fail explicitly. Source-specific F/F
range4 vs2, E-attraction, desolvation sign/zero/asymmetric protein-zero gate,
distance cutoffs and final factor1/2 are retained, not replaced with a physical
forcefield model. CUDA/OMP source audit is not measured GPU equality. BM2 tests
use three authentic poses with full2672x2672 atom pairs, not its full native grid.
