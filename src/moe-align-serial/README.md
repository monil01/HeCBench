moe-align serial reference
==========================

`make` builds plain C++17 with g++, without GPU, OpenMP, threads, or external
libraries. `make run` invokes `./main 100000`, as in the CUDA Makefile. The CLI
requires exactly one positive integer repeat count. Malformed, zero, negative,
or overflowing counts are rejected instead of invoking the CUDA source's
undefined/uninitialized zero-repeat behavior.

The standard sweep is unchanged: tokens {1,3,256,4096,8192}, experts {32,128},
topk {2,3,4}, block_size=32, in that nesting order. All 30 cases run all 100000
repetitions. No moe-align entry/test contract exists in benchmarks.yaml. No
external data files are required. Each case resets std::mt19937(19937), retains
the shuffled permutation between rows, and calls std::shuffle as in CUDA.
Reproducible initialization assumes the same C++ standard library shuffle
implementation; it is not equivalent to Julia's RNG/shuffle.

Flattened assignment indices are grouped by expert. Each expert's assignment
count is rounded up to block_size; padding is sentinel numel. The total is the
sum of those rounded counts. Each active block receives its expert ID; unused
block labels are zero and unused token slots remain sentinel. Buffer-capacity
rounding and the numel<num_experts cap match the CUDA driver exactly.
Everything is signed 32-bit integer arithmetic, without floating-point error.

For numel<1024 and experts<=64, outputs use the CUDA small-batch order:
thread t processes t,t+stride,..., and thread t's assignments precede thread
t+1's assignments within each expert, stride=max(experts,32). The larger
CUDA path scatters with atomics and does not specify within-expert order.
The serial version deterministically uses increasing flattened index for that
path; memberships, padding, labels and total match its mathematical contract.
The optional expert-map pointer supports remapping, merging and -1 filtering.
CUDA wrappers always pass null token masks, zero model offsets and inactive
expert ID zero; these benchmark defaults are preserved without unused
Multi-LoRA/mask APIs. Negative/out-of-range input IDs are safely skipped;
the CUDA small path assumes valid IDs and the large path skips IDs>=experts.

The timing loop uses steady_clock around all repeated calls, including their
scratch-vector allocations and full count/prefix/fill/scatter computation.
Input generation, output allocation, sorting oracle and self-checks are outside
timing. Source timing labels, float microsecond formatting and PASS/FAIL output
are retained. A failed check now returns nonzero, and sorted-index bounds are
checked before dereferencing. Normal output shape is unchanged.

The original self-check is retained and strengthened with an independent
sort-based oracle: sort (expert,index) records using the proper within-expert
order, append padding per group, and derive block labels. Every output slot,
unused tail and total are checked exactly after every case's timed repetitions.
This oracle does not use the port's histogram/prefix/scatter implementation.

`make smoke` runs all 30 original shapes with repeat=1; it is a bounded run,
not evidence that the 100000-repeat standard workload completed. `make check`
runs a separately named literal analytical fixture, 240 independent sorting
tests (including 1023/1024 branch boundaries, 64/65 experts, maps, merges,
filtered/empty inputs, block sizes 1/4/32), corruption rejection, and invalid-ID
filtering. No test fixture substitutes for standard initialized inputs.

`DEBUG=yes` builds the original debug sweep: tokens4, experts4, topk3, block4,
with shuffle and actual-output diagnostic lines. CMake builds release behavior
unless DEBUG is explicitly defined via compiler flags.

`python3 -B cross_verify.py` uses tools/verify_coverage.py's environment and
canonical comparison rules. It attempts to compile unchanged CUDA source into
.porting-state/porting_logs/moe-align-serial/cuda-main; other model directories
and coverage.db are untouched. It compares all 30 shapes with repeat=1 (focused
check, separate from standard verification). Exit2 means CUDA unavailable, not
comparison success. Canonical stdout matching establishes compatible self-check
behavior; exact atomic ordering is not claimed.
