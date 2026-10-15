# Pathfinder serial reference

The original OpenMP driver and CUDA `pathfinder` kernel are authoritative.
`make run` executes `./main 100000 1000 5`: columns, rows, **pyramid height**,
not repetitions. It generates all 100,000,000 signed-int weights in row-major
order with `srand(9); rand()%10`, then performs all 999 row transitions as
199 height-five pyramids and one height-four pyramid. Each launch retains
the source's `floor(rows*cols/250)` teams and 250 lanes, including inactive
teams. There is no reduced grid or alternative whole-grid DP in production.

`pyramid` explicitly executes initial lane loads, the source barrier, every
lane's temporal min/add phase, the barrier, every computed lane's shared
`prev` update, and the following barrier before the next temporal phase.
The fixed height-based border remains unchanged for the final partial launch.
All source clamping, tie ordering, integer arithmetic, debug writes and buffer
swaps are retained. Debug writes are idempotent ones, serialized in team/lane
order. All successful native arithmetic is exact, with no numerical tolerance.

`OUTPUT=yes` enables original `BENCH_PRINT` input/first/final rows. The default
is the original `OUTPUT=no`, preserving its two timing lines and no native
PASS claim. CMake supports `PATHFINDER_OUTPUT` and `PATHFINDER_BUILD_TESTS`.
No external dataset is needed. The alternate metadata invocation is
`./main 1000 1000 100`; its last argument also means pyramid height.

## Safety boundaries

Malformed/nonpositive arguments, signed wall/cost indexing overflow, empty
pyramid interiors, or insufficient ORIGINAL team coverage return nonzero;
they are not silently repaired with a different grid or workload. Actual
debug indices outside the original fixed 16384-entry buffer fail safely
instead of writing out of bounds. These guards do not change the standard.
Heights above 124 remain legal when the actual temporal iteration count is
smaller and the original grid covers the shifted halo. A single row is the
zero-transition identity. Original unused `result` allocation is retained.

## Independent validation

`verify.cpp` tests 358 shapes, every temporal pyramid output and column,
including widths around 250-lane boundaries, height 100/124, partial pyramids,
extra inactive teams, constant/zero walls and exhaustive tiny legal paths.
`source_cpu.h` is a test-only manual phase translation of the original CUDA
kernel (with OMP's initialized debug buffer); it is explicitly NOT an
independent oracle. A separately structured padded 64-bit min-plus row DAG
and exhaustive path enumeration provide independent exact expected costs.
Wide integers are confined to that oracle, not production precision.

The full standard validator checks every generated weight against the source
RNG stream, all 999 independent row updates, every column of selected actual
rows 5/10/505/995/999, all final costs and 16384 debug entries against the
original-source phase adapter, replaying the full original grid. No GPU run
is claimed: this is a manual source CPU comparison plus independent math.

`PATHFINDER_EVIDENCE_DIR` optionally captures those selected actual stage
arrays plus the full wall, final costs, debug flags and counts. Snapshot
memcpy durations alone are subtracted from kernel/overall timing; all evidence
file I/O is after timing. Without the variable, no snapshots or files are
written. There is no cache, alternate computational kernel, or skipped step.
The source's offload timing label is retained for parser compatibility and
does not claim device execution.

Validation scripts and durable full-run evidence are in the benchmark's
private `.porting-state/porting_logs/pathfinder-serial/` directory. Full
standard is not PASS until both the actual Make run and full actual validator
exit zero. Builds disable automatic loop/SLP vectorization as well as using
no authored SIMD, threads, GPU/offload or new templates.
