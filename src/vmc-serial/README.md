# Serial VMC reference

`make run` executes the original `./main 100`:57,344 walkers,100,000
equilibration proposals per walker, then100 sampled blocks of5,000 proposals.
The complete workload is34,406,400,000 proposals, each consuming exactlyseven
original LCG draws. No reseeding, warmup reduction, sample caching or alternate
generator is used. Coordinates,wavefunctions,statistics and reductions retain
FP32. Original per-block summary accumulation uses FP64 with FP32 squares.

The propagator retains the source trial wavefunction
`(1+r12/2)*exp(-2*(r1+r2))`, coordinate proposal and squared-wavefunction
Metropolis acceptance rule. The original reduction is serialized explicitly:
224 logical teams of256 lanes, followed by one team of224 lanes, with every
publication and128,64,...,1 tree stage. This corrects the inherited one-lane
stub, not the source sampling algorithm. All128..1 stages matter for224 lanes.

Original100 completed:all102 initial/equilibrated/sample snapshots matched a
separately executed literal-source CPU control bit-for-bit. Every actual saved
RNG state also matched independent affine modular exponentiation. Independent
wide geometry/wave checks and whole-vector sums covered all5,849,088 saved
walker states; maximum wave absolute error was1.197e-7, within the fixed
runbook fallback `1e-3*max(1,abs(expected))`. This is not a wide-precision replay
of every proposal; independent acceptance/trajectory checks are bounded tests.

The2239448-check fixture suite covers uint64 modular LCG arithmetic,source
float conversion,all state fields,geometry/exchange symmetry,explicit seven-draw
Metropolis decisions,full57344-point initialization/propagation and all reduction
widths including the last team/lane. Make,CMake/CTest and unsuppressed ASan/UBSan
passed. Full-geometry bounded native/source/sanitizer adapters used8 equilibration
steps and2 blocks of7 steps only as supplementary diagnostics; they do not
replace or claim the full100-block sanitizer/CMake standard.

The measured native full workload printed r1=.843306,r2=.843359,r12=1.299814,
acceptance19.3%,average sampling kernel7.482307s per block. Stochastic estimates
are not exact physical predictions. Independent integration of the specified
trial distribution gives533/632 for either radius and1643/1264 for separation;
their comparison is descriptive,not a deterministic source-output tolerance
or an assertion about an exact ground-state model. Source uncertainty estimates
and their FP32 cancellation limits are retained,not precision-adjusted.

`make check` runs the fixtures. Optional `VMC_STATE_DIR=<existing directory>`
writes observed states after the original timed regions; it never supplies
expected values to production. `python3 check_state.py <directory>` checks a
full capture (NumPy required for this diagnostic only); `--source <directory>`
also compares every byte to the separate control. Invalid arguments/allocation
or snapshot-I/O failures return nonzero. Native has no original PASS/FAIL label;
none is invented. No GPU execution,bitwise GPU parity or speedup is claimed.
