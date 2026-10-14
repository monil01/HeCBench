# MCMD serial

Plain host C++17 restoration of the original MCMD application, not a replacement
MD/Monte Carlo algorithm. `main.cpp` is the complete original CUDA-directory
driver with safe CLI/invalid-loop guards and optional diagnostic output. Its
original included helpers remain read-only in `../mcmd-cuda`. The existing
complete serial force body is unchanged. Neither production build nor execution
uses CUDA, OpenMP runtime/offload, threads, authored SIMD or vendor compilers.
The `GPU` macro only retains the original input dispatch to this scalar kernel;
inherited `GPU`/`Device offload time` output labels do not imply device execution.

## Build and original standard

```
make
make check
make run
```

Do not start `make run` while an original standard is already live; consult the
private checkpoint before coordinator monitoring/reproduction. Make copies the
two authenticated tracked primary inputs into ignored `dataset/` and runs
`../main mcmd.inp` there. Original sources/data are never overwritten. CMake:

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

Original standard is NVT298K Nose-Hoover, molecular translation/rotation, LJ and
Ewald(kmax3), 50A cubic box, cutoff12A, source alpha=.14, dt1fs/final10fs. Source
executes inclusive steps0..10: initial force plus ten full state updates, with
original energies/observables and output at0/10. No repeats/stages are capped or
cached. The 3379 input ATOM records include 8 visualization box vertices, skipped
by the ORIGINAL parser. Actual work is all 3371 atoms/955 molecules (933 waters,
22 octanes). All arithmetic remains source double. `srand48(123)` and original
prototype/species-order RNG consumption (2865 thermal sign draws) are unchanged.

Input blob IDs: input.pqr `9ddaacd9d1d794efcfe5a608082d59c13ad0e4b3`, mcmd.inp
`6c30899ee4b85470f5166039f62e4b47971502f8`. No synthetic standard data or external
download needed. Data, executables and generated output remain ignored.

## Validation

`accuracy.cpp` is diagnostic-only: actual original OMP force source compiled
with ignored pragmas/no OpenMP runtime, exact full-lane force probes for all
three potential forms, lengths/tails/frozen/same-molecule/zero-site cases;
independent long-double pair ENERGY finite differences for LJ, screened/full
signed-sphere Ewald, charge-dipole and damped dipole forces; known LJ/cutoff,
Newton symmetry, singularities, LCG RNG, all ensemble Boltzmann ratios and
actual MC accept/reject draws; source CPU LJ/Ewald helper comparison; NH,
COM/torque/inertia/rotation/PBC/thermal setup and fixed-iteration dipole fixtures.
20,421 checks pass; maximum mathematical scaled error about1.47714e-9.

No original active numerical comparison gate exists. Independent gates use the
runbook fallback `abs(got-expected) <= 1e-3*max(1,abs(expected))`, never widened;
literal source comparisons are bit-exact, not tolerance-based.

`validate_force.cpp` is a separately built full-trajectory diagnostic wrapper,
never linked into production. It compares every actual force evaluation against
the actual OMP source body (all 3371 atoms), and the diagnostic driver can capture
all11 states. `check_trace.cpp` includes NO MCMD source/helper, independently
reconstructs every translational/angular/NH/PBC step using long double, checks
all atom coordinates, full molecular COM/force/torque, initial RNG and complete
kinetic energy/temperature. Its command is `make check_trace` then
`./check_trace path/to/full-source.trace`. It requires all11 original states.

Optional `MCMD_STATE_FILE=/absolute/owned/path` emits an exact hexadecimal
MD final-state snapshot AFTER original total-wall timing. Diagnostic-only
`MCMD_DIAGNOSTIC_TRACE` enables per-step snapshots with `MCMD_TRACE_FILE`.
Snapshot contains defined active atomic/molecular dynamics and physical
observables, not arbitrary object padding/unused uninitialized members.
Full original native output must compare to the source-gated trajectory snapshot
and all original numerical output artifacts, not simply exit0/native markers.

SAN: final mathematical/source suite and mixed-species authentic29-atom fixture
all10 updates plus nine negative CLI cases run with unsuppressed ASAN/UBSAN.
Native/CMake/SAN fixture states and all five original output artifacts exact.
This is NOT a full3371-atom standard SAN claim. Private manifest/checkpoint
records actual full-standard/source-job completion and exact hashes/exit files.

## Preserved limitations

GPU is unavailable: source/manual audit + CPU-source execution only, not a
measured GPU match. GPU atomic scheduling is nondeterministic; scalar i order is
the deterministic source serialization, not a promise of GPU bit equality.
Source force inverse-volume formula has a nonorthogonal determinant-index typo;
original standard is orthogonal. Source GPU path leaves virial accumulator zero,
so displayed pressure is its ideal-density/input-T result, not independently
validated physical virial pressure. These were not numerically "fixed."
Source exact overlapping LJ sites remain nonfinite; source t=0 timing displays
can contain inf/nan; unused uptake statistics need not be meaningful. Optional
MC, flexible/polar and optimization helpers remain original, but the standard
does not exercise every optional application mode. Independent force physics
checks are fixtures, not a fresh high-precision full-scale Ewald force oracle.
