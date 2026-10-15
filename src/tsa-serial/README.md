# Serial TSA (source Trotter-Suzuki checkerboard update)

`make` builds with a host C++ compiler. `make run` is the unchanged original
`./main 1024 1024 100`, running float32 and float64. `make check` runs source
CPU and independent mathematical accuracy. CMake builds the same three local
targets (`main`, `accuracy`, `check_state`); CTest runs accuracy.

## Original algorithm and data

This is not an FFT, sequence aligner or generic integrator replacement. The
original complex Gaussian initializer is retained verbatim, including its
double expressions followed by source `complex<T>` casts and exponential.
No RNG or external data/DVC files are involved. Source coefficients are
`T a=cos(0.02), b=sin(0.02)`. Each physical step performs exactly the eight
pair sweeps `12344321`: vertical-forward, horizontal-forward, vertical-backward,
horizontal-backward, horizontal-backward, vertical-backward, horizontal-forward,
vertical-forward. Native reference and production both execute every repeat.

The original 16x16 logical lanes use 16x96 shared tiles for float32 (three
black register cells/lane) and 16x32 for float64 (one/lane). Halo sizes are3/4,
inner tile extents10x88 or10x24. Every group loads its tile, all lanes load
their private black registers, then all lanes complete each pair stage before
the next stage, and finally publish registers/store the interior. Original
pair functions and arithmetic are unchanged. Original existing templates are
retained; no new template framework, threads, authored SIMD, offload, library
solver, result caching or reduced work is introduced. The full standard has
103x12 float teams and103x43 double teams per physical step, all256 lanes/team,
and100 physical steps/type with actual ping-pong updates.

`reference.h` is the original CUDA CPU-check header copied locally, not the
production kernel. Its `float a,b` parameters even for double and `float`
temporary values in kernel3 are deliberately preserved. Native tolerance is
the source absolute `1e-3` for each real/imaginary component. Neither production
precision nor tolerance is changed to make that mixed-precision checker agree.
`-ffp-contract=off` makes the written host multiplication/addition order
deterministic for source-body bitwise checks; no measured GPU-FMA equivalence
is claimed. Timing is the actual source chrono kernel-loop interval and source
average/labels, excluding initialization, reference, snapshots and accuracy.

## Safety and failure semantics

Source tile slots outside the physical domain are uninitialized yet read by
discarded halo lanes. Those slots now start at zero to avoid undefined reads;
all pair guards remain source-exact. Physical boundary guards isolate those
slots from retained outputs. Source-body full-array equality and independent
math verify the retained interior and edges. The original100-step workload
still executes even for points where the Gaussian underflows or remains zero.

The source CPU reference unconditionally processes a second row in its two
vertical functions. Only undefined height-one cases now skip those nonexistent
vertical edges. No change applies to the original1024x1024 standard. Positive
CLI integers, overflow-safe source int geometry and native finite results are
checked; invalid inputs fail, not wrapped sizes or silent repeat caps. Both
types still run and print source PASS/FAIL. Failures now return process exit1;
NaNs cannot pass the source's `fabs(NaN)>tol` hole. A private fault-injection
driver validates this behavior without modifying production.

## Separate validation

`source_cpu.h` independently lowers the actual source CUDA pair body to an
untiled black/peer traversal in the same eight barrier phases. It preserves
source T operands/temporaries and assignment order and calls no production
kernel/helper/reference. Its float and double initializer bodies are literal
original source bodies. All actual output components compare bitwise to this
CPU source implementation, not just native PASS markers or sampled values.

`math_oracle.h` is a genuinely separate out-of-place long-double complex matrix
action: every site, including red endpoints, reads the preceding whole field
through a global involution. It uses no tiled storage, black-lane registers,
in-place pair helper or production code. The analytic Gaussian is computed
independently in long double. Every component uses the original absolute1e-3
gate; precision is not changed in production. Known i-swap/norm preservation,
two-cell closed-form squared rotation, a=1,b=0 identity, tiny/odd domains,
all physical/local pair boundaries, halos, tile tails, unique output ownership,
and the actual1024x1024 shape are checked. Bounded accuracy includes the full
shape for one diagnostic step, explicitly not a reduced standard run.

For complete original-standard validation, set `TSA_STATE_DIR` to an existing
owned private log directory when invoking `make run`. After timing, native
captures every actual real/imaginary and original CPU-reference array for both
types. `./check_state <dir>/float.state <dir>/double.state --standard` requires
exact1024x1024/100 metadata, replays every step using separate source CPU and
independent mathematical fields, then checks all native components for finite,
bitwise source equality and original-tolerance mathematical/reference accuracy.
Snapshots are diagnostic output only, never production inputs or cached work.

GPU unavailable: original OMP/CUDA sources were audited read-only and adapted
for CPU source checks; this is not an actual GPU comparison. Private logs hold
gate exits, provenance, snapshot and freeze hashes, failure probes and handoff.
