# Reaction CPU serial reference

`make run` preserves **./main 10000**, the original128x128x128 grid,
pencils2, zero-flux boundaries, Gray-Scott constants and10000 **stateful**
timesteps. Every timestep recomputes all six directional derivatives, both
diffusion fields, both reaction rates and both Euler updates. No smaller
grid, cached equilibrium, reset-per-repeat, analytic replacement or shortened
run. kernels.cpp remains an included fragment; compile only the parent TU.

The serial derivative functions restore every original logical team/lane:
all pencil values load before computing; periodic endpoints load after the
first barrier and before the second. The literal FP32 stencil expressions,
left-to-right three-axis sum, a*b*b reaction association and update arithmetic
remain unchanged. Both periodic and zero-flux APIs are implemented. P1:
the periodic128/pencils2 storage needs260 floats, not sourceOMP's256.
Axis-sized complete buffers replace that unsafe limit; incompatible pencil
shapes are rejected rather than silently dropping cells.

util.h is the original RNG/cube/statistics helper locally copied with an
explicit small-dimension guard. Seed123 mt19937 and
uniform_real_distribution<double> returning float are preserved, as are
the initialization draw order and10x10x10 central overwrite. Original
std::min/max statistics and formatting remain. The source has **no native
PASS/FAIL self-check or tolerance**, only final minima/maxima; this port does
not invent one. Nonfinite final states now fail explicitly outside timing.
All nine buffers have normal RAII lifetimes.

CLI accepts the original nonnegative timestep count, including0 (initial
state); malformed/negative/overflow values fail. Optional
REACTION_INPUT_DUMP/REACTION_OUTPUT_DUMP paths export all A then all B float
values outside the measured region; default output labels are unchanged.
The steady clock measures the complete original timestep pipeline, excluding
initialization, exports, final finite scan and statistics.

`make check` uses separately rounded elementary operations and global-grid
indices to compare all phase outputs, including the full128-cube, both
boundaries and noncubic/odd/pencil cases. Constant/quadratic derivatives,
conserved discrete flux and homogeneous equilibrium provide closed forms.
`fullcheck initial.f32 independent.f32` independently integrates every
cell-centred equation for the complete10000 timesteps with ping-pong state;
it imports no production kernels. Production remains the literal phased
pipeline, not that fused mathematical oracle.

No authored templates, SIMD, threads or offload; contraction/vectorization
are disabled. GPU unavailable: read-only OMP/CUDA audit plus source/RNG and
independent host/math verification—not a measured GPU match.
