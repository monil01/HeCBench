# PARTICLES scalar reference

`make` builds only the original true translation units: main.cpp,
particles.cpp and bitonicSort.cpp. Included `*_kernels.cpp` fragments are not
standalone translation units. Build with ordinary g++ or standalone CMake.

Original standard: `./main 10000` (`make run`). This is10000 successive state
updates, NOT repetitions from initial state. Defaults are unchanged:16384
particles,64³cells, timestep0.5, radius0.023, source1973seed/3rand draws per actual
particle, source gravity/material/collider/world-origin parameters. No cap,
precomputed state, cached sort or reduced particle/grid size is used.

Every update executes integrate->hash->source bitonic sort->cell range/reorder
->collision. The network retains512local tiles/256logical comparators, global
merge128logical lanes and local merge phases. All source lanes/compare-exchange
phases are complete. Descendingdir0 intentionally swaps EQUAL keys, so replacing
it with a stable/std sort changes particle IDs/force accumulation. Full27cell
neighbor traversal, source pair/cursor forces and all boundaries are preserved.
All arithmetic remains source FP32, including collision force added directly to
velocity without an extra invented timestep factor. No authored SIMD/templates,
threads, offload or promoted-precision physics. Source coincident-particle
distance0 division remains a documented singularity, not an epsilon workaround.

Original timing labels remain; final finite/permutation/range checks are untimed
and are NOT a mathematical reference. To retain an exact final diagnostic state:

```
PARTICLES_STATE_FILE=/path/in/owned/private/logs/final.state ./main 10000
make trajectory_check
./trajectory_check /path/in/owned/private/logs/final.state
```

The separate checker replays ALL recorded updates from the actual source RNG
initialization, actual unmodified OMP scalar physics bodies, independent
whole-array bitonic representation with original comparator/ties, and explicit
source cell runs. It compares every final position/velocity/reordered state,
hash/index and cell boundary exactly. Never included/called by production.
No OpenMP flags/runtime execution is used; source CPU diagnostic includes the
host compiler's original OpenMP header solely to compile original source bodies.

Native dump format is host32bit integers/IEEEfloat:8byte`PARTS01\0`, four unsigned
fields(particles,cells,updates,gridside), positions/velocities/reordered positions/
reordered pre-collision velocities, hash/index, cell starts/ends. Source leaves
empty-cell ends uninitialized or stale, never reads them. ONLY their serialized
diagnostic representation is canonicalized toUINT_MAX; production workspace is
unchanged. All serialization/check/replay occurs outside benchmark timing.

`make check` validates every phase and state on the full16384-particle128-update
prefix, separate small dense trajectories, source RNG consumption, all network
variants/directions/duplicate tie values and bijective multisets, independent
long-double pair/all-pair/cursor/Euler/boundary/hash/range/tail math. This prefix
does NOT replace the original10000updates/full replay. Source macros
MAX_EPSILON_ERROR5/THRESHOLD.30 are unused in original executable, not acceptance
tolerances. New independent math uses the runbook fallback1e-3scaled; actual
source state comparisons are bit-exact. GPU unavailable: no measured GPU-match
or independent high-precision full chaotic trajectory claim.
