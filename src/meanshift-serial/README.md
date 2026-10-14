# Serial mean-shift

`make run` restores original10,000 genuine CSV points and1,000 iterations for
BOTH naive and tiled implementations. All FP32 Gaussian distances/weights,
Jacobi buffer swaps and source centroid criteria remain. RADIUS60 compares
SQUARED distance directly; sigma4, min-distance60 and real-distance10 unchanged.

Tiled code performs all64 lane loads before computations, every neighbor tile,
validity masks and partial final tile. It is not an alias of the naive function.
Inactive source lanes' out-of-bounds reads are safely omitted. No early
convergence, cached results, data prefixes, authored SIMD, threading or offload.

`make check` covers full-shape naive/tiled equality, exact radius boundary,
isolated/origin/tail cases and independent wide one-step Gaussian equations.
The latter uses runbook default scaled1e-3 because the source provides only
cluster-quality thresholds, not per-coordinate accuracy bounds. Production
remains FP32; ideal full-double trajectories/GPU execution are not claimed.
The native full run additionally checks all final variant coordinates exactly
and finite, outside timing. Malformed/missing/nonfinite CSV data rejects safely.
