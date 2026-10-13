D3Q19 BGK serial reference
=========================

Build with `make`; run `./main <N>`. `make run` retains the CUDA workload,
`./main 128`: ten trials, each with 1000 warmup and 1000 measured iterations.
Each trial reinitializes both population buffers to density 1 and velocity 0.
There are no random inputs, seeds, external files or required datasets.
N must be at least 3, and population indexing must fit a signed int.

The complete D3Q19 pull-streaming/BGK computation is retained: periodic index
wrapping, fixed outer bounce-back walls, a moving z-min wall with x-directed
velocity .02, wall-neighbor flags and opposite-direction masks, reflection,
moving-wall corrections, macroscopic density/velocity, equilibrium, collision,
population-buffer swapping and kinetic-energy output. The source's wall
priority at edges and corners is preserved. Population/density arithmetic is
double, velocity fields are float. The unrolled mixed float/double equilibrium
and float products in the energy sum remain as in the source.

kernels.h is mechanically translated from the CUDA source: device attributes,
templates and launch-index expressions are replaced by ordinary serial loops
and D3Q19 specialization. No GPU runtime, threads, OpenMP or vendor libraries
are used. Floating-point contraction is disabled for reproducible ordinary
host arithmetic; CUDA fused arithmetic may differ within the source tolerance.

The original CUDA code ORs into uninitialized boundary bitmasks. This port
zero-initializes masks and otherwise-unused direction slots to make the
intended boundary geometry deterministic. This source defect correction is
documented rather than emulating arbitrary allocator contents. Unused GPU
force/host-copy buffers are omitted. Invalid dimensions fail clearly, and a
failed N=102 regression returns nonzero (the source returns zero even on FAILED).

Output retains omega, warmup/benchmark labels, iteration-149 energy, optional
N=102 regression OK/FAILED and ten values under `Performance: MLUPS`.
Real steady-clock nanoseconds measure only the final 1000 iterations of each
trial. Setup and initialization are excluded; energy output occurs in warmup.
MLUPS counts all N^3 sites per source convention, including skipped outer walls.

Validation versus standard workload
----------------------------------

`make smoke` runs N=6 with all ten trials and all 2000 iterations per trial.
This uses a smaller domain and does not prove completion of N=128.
`make check` tests uniform zero-lid equilibrium analytically, then compares
non-equilibrium population evolution against an independently written generic
direction/weight, array-of-structures solver at N=3,6,9 for 20 steps. Its
canonical double equilibrium differs from the source's mixed precision; a
strict absolute 1e-7 population/velocity bound is documented for these checks.
`make regression` runs only 150 steps at N=102 and checks the source's known
iteration-149 energy 2.09868507623 with its original strict 1e-7 tolerance.
It is an independent expected-value test, not the full N=102 CLI workload.

benchmarks.yaml lists d3q19-bgk but supplies no test args, regex or timeout
override. Standard validation remains `make run` at N=128; all ten original
trials completed, each with 1000 warmup and 1000 timed iterations. Independent
population checks and the unchanged strict energy regression were rerun and
passed. Consult the manifest/checkpoint for historical timeouts and unavailable
GPU execution; neither is recorded as a successful GPU comparison.
