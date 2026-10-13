Hungarian serial reference
==========================

`make` builds plain host C++17, without GPU/runtime/concurrency dependencies.
`make run` invokes `./main output.txt`, the unchanged CUDA command. Exactly one
output filename is required. As in CUDA, stdout is redirected to that file;
the real aggregate computation time is printed to stderr. A current ctime
header, test indices, per-test timing lines and total-cost lines are retained.
The source has no PASS/FAIL output; the serial main adds no success shortcut.
It verifies complete optimal assignments before printing each total cost.

Default workload is ten problems: a1000x1000 random region in a1024x1024 matrix,
not2048x2048. Integer costs use the original continuous default_random_engine
seed45345 and uniform_int_distribution(0,1023), generated column then row.
Dummy diagonal entries are0 and all other padded entries areINT_MAX. YAML
lists hungarian but has no test metadata. No input file or missing dataset.

solver.cpp translates all six source algorithm steps: row/column reductions;
zero compression; greedy stars; covered-column counting; priming and covers;
alternating-path inversion; uncovered-minimum slack adjustment and recompression.
Parallel conflicts/atomic ordering become deterministic column-major scans and
one alternating path at a time. Assignment identities may differ on equal-cost
ties, but minimum objective and complete permutation are the observable contract.

Input costs and normal total-cost formatting remain signed32-bit. Reduced-cost
intermediates use signed64-bit exact integer arithmetic: INT_MAX padded edges
can otherwise overflow when covered-row adjustments add a positive minimum.
They remain finite INT_MAX costs, not silently discarded/infinite edges. The
solver does not reproduce undefined signed overflow or unsigned-byte slack wrap.
Total-cost sums use64-bit internally and reject out-of-range source-int output.
This deliberate internal-width deviation is recorded as P1. There is no float
optimization or precision tolerance in the assignment problem.

Reusable workspace and cost-to-slack copying are outside timing. Each call's
array initialization, reductions, zero compression, covers, searches, full
augmentations and adjustments are inside steady_clock timing. Result copying,
oracle computation, certificate checking and file I/O are outside. Source
float seconds formatting is retained for individual times; aggregate seconds
uses double. No timing is fabricated.

Every standard case is independently solved outside timing by a primal-dual
shortest-augmenting-path algorithm. It uses potentials and column distances,
not the primary solver's slack/zero/star/cover machinery. Verification checks
both permutations, equal objective, dual feasibility for every matrix edge,
tightness at the primary assignment and matching primal/dual objective. This
is a complete optimality certificate, not two calls to the same implementation.

`make check` validates229 independent cases, including a named nonsymmetric
literal fixture of cost5, exhaustive permutations through size8, negative costs,
INT_MIN/INT_MAX values, padded matrices and corrupted permutation/certificate
rejection. `make smoke` separately builds the source's USE_TEST_MATRIX4x4
fixture, which has known cost20, into smoke-main/smoke-output.txt. It does not
replace or reduce the normal main or prove the ten standard runs completed.

Source build options are retained: EXTRA_CFLAGS='-D_n_=8 -D_range_=16' gives100
full8x8 tests; USE_TEST_MATRIX selects the4x4 literal matrix; CHAR_DATA_TYPE
narrows generated input values to unsigned-byte costs (MAX_DATA255). Arithmetic
still uses exact wide slack instead of reproducing CUDA overflow/wrap. Default
Makefile/CMake builds remain the full32-bit, ten-case workload.

`python3 -B cross_verify.py` attempts an existing src/hungarian-cuda/main with
driver/device preflight. All output arguments target the owned per-port state
directory; no CUDA source directory rebuild/clean/write and no coverage database.
If available, it runs all ten existing-CUDA cases and compares exact objective
sequences with independently verified serial output, ignoring timestamp/timing.
Exit2 means unavailable, not passing GPU comparison. CUDA wrapper errors are
checked in its redirected file, not assumed successful from process exit0.

The MIT license and original attribution are retained in LICENSE. Supplemental
Julia source was read but not used as an oracle because its greedy assignment
and dimensions differ from the complete CUDA Hungarian benchmark.
