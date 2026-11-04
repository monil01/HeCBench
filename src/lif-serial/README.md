# LIF scalar source-faithful reference

All OMP/CUDA drivers, kernels, helpers, recipes and metadata were read before
repair. The existing serial update body is already correct and is moved VERBATIM
to an external TU/noLTO, not replaced by a generic neuron solver. Original owned
`reference.h` is byte-identical to CUDA's helper and remains unchanged.

## Original physical work, not the inherited reduced recipe

`make run` is restored to **`./main 10000 32 30000`**, matching all original OMP/
CUDA recipes. The three arguments mean neurons-per-item, number-of-items and
dependent time steps, NOT independent repeats. There are **320,000 neurons**,
**30,000 physical time-step calls /9,600,000,000 neuron updates**, no warmups.
The original source CPU helper then performs the SAME full30000step trajectory.
Production keeps original time-outer/neuron-inner order, persistent states, all
physical updates and source indexing i%neurons_per_item /i/neurons_per_item.
No trajectory reordering, periodic shortcut, closed-form production/cache,
authored SIMD/new templates/offload/threads or precision/work/tolerance cuts.

Official `benchmarks.yaml` test1000/1000/400 is a DIFFERENT shape, also fully run
and independently validated in `make check`; it never replaces the original
Make standard. Timing remains the original uninterrupted step loop in microsecs
per step, excluding all capture and subsequent CPU-reference work.

Source FP32 dt=0.1,tau_rc=10,tau_ref=2 and all operation order unchanged:
current=bias+gain*encode; dV=-expm1f(-dt/tau_rc)*(current-oldVoltage);
voltage=max(oldVoltage+dV,0); decrement refractory clock; clamp1-ref/dt to[0,1];
multiply voltage; spike only when voltage>1 (STRICT), then reset voltage to0 and
set refractory time to tau_ref+dt*(1-(voltage-1)/dV). Spike amplitude is1/dt.
Negative refractory clocks KEEP decreasing; never clamp them or add a reset.
Initial voltage is1+uniform, initial refractory is(rand()%5)/10.f. Input order:
encode items, interleaved initial-voltage/refractory per neuron, interleaved bias/
gain per neuron-within-item; srand123. Full original raw draws **660,032**.

## Native predicate and important source limitations

Original final-step spike count printing and `min(hostCount,deviceCount)` sorted
spike-refractory prefix comparison with absolute **0.1f** are retained. It is a
weak native predicate (does not check nonspiking states/count equality), so the
separate actual validator checks ALL final voltage/refractory/spike bits against
original full CPU and prescribed-FP32 trajectory. Native FAIL now exits nonzero.
No source coefficient, rounding, reset or event threshold was changed.

Source initial voltage can already exceed threshold even when dV<=0. Its spike
interpolation is then poorly conditioned and can create VERY large refractory
times; at dV=0 it divides by zero. These behaviors are preserved and explicitly
fixture-characterized, not epsilon/clamp/precision repaired. fmin/fmax production
and original CPU ternaries differ for NaN refractory inputs; invalid-domain
classification is documented, not falsely claimed identical. All actual final
state fields must be finite for full source validation.

Full source-accuracy PASS is NOT a claim of exact-real biological-model accuracy.
Source FP32 clocks/event thresholds can deviate from a true analytic flow over
many steps, especially near the initial spike interpolation singularity. The
official metadata case has exact source state bits but98 model event-branch
differences vs true arithmetic and max final refractory difference919.58666
(large initial refclock403328); no tolerance has been widened to hide this.
Actual full-run real-model discrepancies are separately quantified and retained.

## Independent verification tiers, not production twice

1. Literal original CPU helper executes every source step; all actual final
   neuron states compared bitwise, stronger than weak native0.1spike-prefix check.
2. Separate test-only prescribed-FP32 interpreter uses wide primitive operations
   with explicit binary32 rounding and wide expm1, never production/reference/
   expm1f. All fixture-step fields/events and every actual final neuron after its
   complete trajectory match exactly. This is a SOURCE-FIDELITY tier, NOT claimed
   as the independent real mathematics by itself.
3. Independent mathematics uses analytic exponential flow J+(v-J)exp(-h/tau),
   piecewise refractory gating and event interpolation. Closed-form nonfiring
   recurrence has a derived contraction/rounding bound, fixed-point/strict
   threshold/boundary fixtures are exact, controlled event sequences agree.
   Full actual parameters/initial states also get complete true-arithmetic
   trajectories; event/state discrepancies are REPORTED, not judged against an
   invented replacement native tolerance or silently made finite.

The test-only per-neuron mathematical trajectory order is not benchmark
production loop reordering or a work shortcut. Source/core remains untouched.

## Build and lifecycle

```
make
make check
cmake -S . -B build && cmake --build build
python3 check/run_standard.py
```

`make check` NEVER launches10000/32/30000. It runs complete source/model fixtures,
full30000step controlled cases, official metadata shape, all source states/events,
independent RNG660032draws and FP32 input conversion, analytic/error/eventmath,
Make/CMake allfixturebyteidentity, ASAN/UBSAN, tails/degenerate shapes, strictCLI,
alloc1..9/IO guards, corrupted-capture rejection and nativeFAIL nonzero.
Smaller fixture shapes are explicitly labeled, not cited as fulloriginal PASS.

Optional `LIF_CAPTURE=/existing/empty/dir` stores ALL source initial/static/final
arrays and final original CPU arrays in13whole files, **10,320,152 bytes** total
at standard. No neuron sampling/lossy replacement/artifact deletion. Initial/
final capture is NOT falsely described as a full time-history recording (that
would exceed115GB). The complete source/CPU work and independent full trajectory
checks are still physically executed; math fixtures examine every step.

Managed foreground one-shot runner freezes source/binaries/helper, records real
native exit/time/PIDs and automatically fullsource/RNG/math/hash validation after
exit0/PASS. Never remove standard.started or duplicate a live full run. Evidence
is private under matching .porting-state/porting_logs/lif-serial/. After actual
completion, focused NON-launching review:

```
python3 check/run_standard.py --verify
```

Standalone CMake replaces unavailable parent MODELserial helper. Malformed,
nonpositive/overflowing inputs and failed allocations/capture IO return nonzero.
No parent/shared/nonserial edits. No accelerator execution/FMA parity claimed;
complete OMP/CUDA source audit plus original CPU and independent model evidence.
