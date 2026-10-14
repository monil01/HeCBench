# Streamcluster scalar reference

Host C++ lowering of the original PARSEC/HeCBench OMP facility-location
algorithm. The original standard is preserved by `make run`:

`./main 10 20 256 65536 65536 1000 none output.txt 1`

All generated points, source `srand48(1)` draws, point/feasible shuffles,
speedy initialization, full gain evaluations, center opening/closure,
facility-cost search, convergence and weighted centroid passes remain.
The gain kernel visits every padded256-lane team, first publishing its shared
candidate coordinates, then evaluating each valid point. FP32 expression and
accumulation order are retained with contraction disabled. No zero-ID runtime
stub, authored parallelism, generic replacement clustering or cached gain work.

`nproc` must be1. Disabled pthread code is removed; no pthread header/runtime
or API shim is required. The legacy unused barrier-context argument is plain
`void*`, always null. Original profiling/output labels are retained for parsers;
they describe actual host work, not accelerator execution. Original code has no
native PASS/FAIL label; successful exit and independently checked center output
are the verification evidence, not an added success message.

Portability/safety repairs: require all nine arguments, checked integer ranges,
dimensions1..256 (original fixed shared buffer), allocation/index products and
finite input coordinates; file/stream errors fail closed. Workspace grows for
actual center counts, and coordinate cache is invalidated between distinct local
searches/chunks. Source all-facility shortcut now reports its actual point count
instead of stale static `k`. Empty EOF after a complete file chunk is handled;
an empty overall stream is rejected. Original heap leaks are freed. None changes
valid original standard arithmetic/work. Diagnostic source comparisons distinguish
these defined edge cases from original undefined/stale-buffer behavior.

`make check` includes all gain scatter columns/membership/acceptance, every point
in a65,536×256 evaluation, odd/tail/small shapes, independent long-double weighted
distance and facility-objective checks, analytic weighted means and a separate
48-bit RNG model. The scalar algorithm is approximate k-median; no global-optimal
clustering guarantee, stability guarantee for arbitrary data or executed-GPU
bit-equivalence is claimed. Decimal center files retain original six-place format.
