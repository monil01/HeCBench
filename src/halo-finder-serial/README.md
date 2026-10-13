Plain serial CPU derivative of HeCBench's halo-finder CUDA benchmark.

Build with `make`; `make run` preserves the original command:
`./main 0.5 0.1 10000 0.1 10 N 12 rcb`.
Arguments remain L, sphere radius, sphere particles, opening angle, trials,
N/S force law, drand48 seed, and optional bh/bhall/rcb/rcbm, leaf size,
build task threshold and `r` random test particle.

The driver generates particles by rejection sampling, builds the selected
tree, computes forces, finds the test particle after RCB reordering, and
prints distance, distance squared times tree-force magnitude, distance
squared times direct-force magnitude, and the analytic sphere prediction.
RCB preserves the original post-build statistics and build-only CPU timing.
No external dataset, parallel runtime, or accelerator library is needed.

The active original CUDA RCB kernel uses softened gravity with rsm=0.1,
source mass only, zero-distance exclusion, and the strict rmax cutoff,
regardless of the N/S flag. Its polynomial grid subtraction is commented
out. This serial implementation preserves that kernel's force expression;
the driver's independent direct comparison and Barnes-Hut paths still use
the selected N/S ForceLaw. Consequently the tree and direct columns in an
RCB run need not agree, just as in the original CUDA benchmark. GPU parallel
summation is replaced by ordered float accumulation over the interaction
list; the default comparison tolerance is 1e-3*max(1,abs(expected)).

All RCB subdivision, center-of-mass, spherical-design pseudo-particle,
monopole/quadrupole expansion, traversal, cutoff and self-interaction stages
are retained. Source templates that distinguish the original monopole and
quadrupole designs are retained; custom allocators use standard vectors.
The serial Timings helper initializes its rank/count and reads local totals.
Original license notices are retained in the derived files.
