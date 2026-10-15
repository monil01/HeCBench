# D2Q9-BGK source-faithful serial reference

`make data` recovers ONLY this port's exact original anonymous DVC archive.
`make run` preserves `./main Inputs/input_256x256.params Obstacles/obstacles_256x256.dat`:
256x256 cells,80000 physical timesteps, Reynolds dimension10, density0.1,
acceleration0.005, omega1.85. Authentic obstacle input has1024 records and1020
distinct blocked cells; four coordinates repeat (idempotent source assignment).
No synthetic input replaces the standard. `make check` runs the recovered,
UNMODIFIED original checker with its original default1percent tolerance.

## Production source mapping

`kernel.cpp` contains the literal original OpenMP cell arithmetic extracted
without algebra changes. Every timestep executes512 teams of128 lanes;
all lane population/moment computations finish before the original ordered
128-lane sum/count reduction. The host performs its original512-team sum
for each timestep. All80000 steps (5,242,880,000 cell updates) execute.

The source fuses force-gated density redistribution at rowny-2 into periodic
pull-streaming. Force eligibility depends on the SOURCE neighbor obstacle and
all three positive remaining west/diagonal populations. Nine populations form
FP32 density/momentum; all nine explicit equilibrium expressions and BGK
updates are retained. Obstacles reverse opposing populations instead of BGK.
Post-collision velocities use the original source grouping/order and `hypotf`;
obstacles contribute zero to speed/count reductions. All nine population
buffers ping-pong each timestep. No generic fluid solver, changed equilibrium,
precision/tolerance workaround, normalization, skipped cells/steps, cache,
new templates, authored SIMD, concurrency or accelerator code is introduced.
Compiler loop/SLP vectorization is also disabled, without changing FP flags.

## Preserved quirks and safety domains

The original timer starts BEFORE tt999 but divides by80000-1000. This off-by-one
timing/label is preserved, NOT corrected by dropping a timestep. The source
final output flag uses `obstacles[ii*nx+jj]`: transposed on square grids, not
physical row-major flags. This native output contract is preserved. Unsafe
CLI shapes nx>ny are rejected rather than reading outside that source array;
valid source128x256 is retained, and kernel fixtures exercise small rectangular
domains directly. Invalid/nonpositive/nonfinite parameters, nx not divisible
by128, undefined warmup/count/index domains or all-blocked means fail nonzero.
Integer parameter overflow is parsed safely. Original unused scratch allocation
is retained; missing source frees for nine temporary SoA buffers are repaired.
Successful native stdout/output labels are unchanged; source has no native
PASS message. Validation never fabricates one.

## Validation, distinct from production

`source_cpu.cpp` is literal original CUDA cell arithmetic with device identity
expressions scalarized; `source_helpers.cpp` is literal original OMP output,
velocity/Reynolds/density helper arithmetic with symbol renames. Neither calls
the production kernel. They are source comparison, NOT an independent oracle
or a claim that a GPU run occurred.

`math_oracle.h` is independent test-only mathematics: source-force eligibility,
wide redistribution, PUSH streaming by velocity vectors, generic quadrature
moment/equilibrium polynomial, opposite-direction mapping, and wide moments.
No production functions or copied explicit nine equilibrium expressions are
used. Production remains FP32. Known quadrature isotropy, equilibrium mass and
momentum, labeled exact periodic streaming/bounce, force mass conservation and
exact IEEE-rounded impulse are checked. The source's ideal force impulse has
real FP32 rounding: measured0.021333217620849609 vs ideal0.021333334967494011 in
the known fixture; this is explicitly modeled, not fixed with a new tolerance.

Accuracy fixtures cover324 shape/obstacle/omega/force combinations,3 steps
each, every population/macro/reduction against original source bitwise and
independent math. Predetermined independent forward-roundoff bounds are
64eps*rho for populations,128eps for velocity-like macros,512eps*max(1,sum)
for grouped norms; these are independent wide-model error bounds, NOT changes
to the original archive checker or source bit-exact comparisons. Negative
force eligibility, force-row obstacles, all-blocked kernel reductions, edge
wraps, small rectangular shapes and all source phase barriers are exercised.

`D2Q9_EVIDENCE_DIR` optionally records actual initial/final9 populations,
obstacles, EVERY team sum/count and host average across80000 steps, and full
9-population+4-macro snapshots at steps1,2,999,1000,1001,40000,79999,80000.
Snapshot observation/copy overhead remains inside the original timed region
(diagnostic timing, not an unobserved baseline); all evidence disk I/O is after
timing. No step is substituted/replayed inside production. The full validator
replays all80000 ORIGINAL source steps, compares every stored reduction and
average bit-exactly, all snapshot/final fields, and byte-compares complete native
text output against original CPU helpers. It independently checks selected
single-step operators (including observed consecutive79999/80000), final macro
reconstruction and mass diagnostics. It does NOT claim a separate80000-step
wide trajectory or full-standard sanitizer execution; SAN covers fixtures and
an actual128x128/1001 driver run. Source precision/mass drift is not normalized.

`cmake -S . -B BUILD -DD2Q9_BUILD_TESTS=ON` builds main+accuracy. Private logs,
real exits, exact commands, source/input/binary SHA256 freeze and manifest live
under `.porting-state/porting_logs/d2q9-bgk-serial/`. Full standard is not PASS
until native, original archive check, full source/independent/schema validation
and frozen-hash gates all exit0. Root owns review/commit.
