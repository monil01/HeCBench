# Serial Bayesian-network benchmark

This is **Bayesian network structure search**, not batch normalization.

The output contains only the populated prefix of the three-slot result
capacity. The original counter records distinct accepted score values; if
the fixed 100-iteration search finds fewer than three, unfilled zero slots
are not Bayesian solutions. The program reports the populated count and
writes it as stored-count.bin when evidence is enabled. All search updates,
duplicate-score comparisons, delayed first sort, insertion order, RNG draws
and iteration counts remain unchanged. Full-capacity results are unchanged;
underfull results retain the original populated-slot order. Evidence still
contains the full three-slot backing arrays, with inactive slots identified
by the count and checked separately as storage rather than scored graphs.
`make run` retains the original `./main result 10`: 45 nodes, binary states,
600 embedded synthesized observations from `data45.h`, all 149,986 parent
combinations per node (0..4 parents), 6,749,370 FP32 local scores, ten FULL score
generations, one full source CPU score check, and all 100 order-search/acceptance/
top-three graph iterations. `initial()` randomizes orders, not the observations.
`srand(2)` and every original random draw, score/log-factorial recurrence,
acceptance rule, first-task strict-maximum rule, FP32 accumulation, timing labels
and source absolute tolerance **1e-3** are preserved. No external data is needed.

## Translation and documented source repairs

`genScoreKernel` retains the source's full parent-combination/node/state/600-row
scans and explicit clearing on every repetition. It is not replaced by the
independent validator's faster contingency mathematics. `computeKernel` runs all
logical teams, all 256 lanes and each lane's WORKLOAD tasks, then completes each
original 128,64,...,1 shared-score/tag reduction stage before the next barrier.
Lane-private parents survive until the winning lane publishes its four entries.
No OpenMP stub, runtime, concurrency, authored SIMD or template is used.

Original sources have additional defects that cannot yield a valid faithful
Bayesian graph if retained literally. The following narrow repairs are explicit:

- Initialize reachable `LG[0]=log(0!)=0`; source left it uninitialized.
- Fill every reduction tag, including ties, and reconstruct all **eight** lane
  bits, not seven. Integer leaf provenance resolves ties to the first enumerated
  task, matching source CPU strict `>` scanning. Score values stay FP32; no
  generic solver, sort, cached scores or closed-form production replacement.
- Decode encoded parent with `<=node`, not `<node`, so the adjacent predecessor
  does not become a self-edge. Stop on zero OR negative unused parent slots.
- The owned source CPU helper initializes its fifth scratch parent slot. It is
  copied from `bn-cuda/reference.h`; only its unused OpenMP pragma, this scratch
  initialization and the same graph decode boundary are changed.
- Check production graph before the CPU helper overwrites it, compare both
  graphs, and check allowed parents, maximum four parents, no self-edges and DAG
  reachability. Failures/NaNs now return nonzero; close/check output files.

These repair source-intended behavior; **literal buggy original parent/graph
outputs are not claimed equivalent**. Unchanged source CPU local-score arithmetic
is checked against the untouched original helper as well as independent math.

## Accuracy and reproducibility

Build `verify.cpp` as a separate host-only test. It checks all combination ranks
against independent lexicographic enumeration, all 256 winner lanes, all 32,896
pairwise tie cases, original state enumeration, source and independent discrete
Bayes/log-factorial fixtures, original source CPU helpers, complete multi-team
parent payloads and 45-node graph fixtures. The test-only mathematical oracle
uses a joint contingency table and independent rank-to-parent mapping, never
production `genScoreKernel` or reduction as its expected result.

With `BN_EVIDENCE_DIR` set to an existing directory, production saves actual
observations, LG, local/reference score arrays, all 100 candidate orders/per-node
scores/graphs, and final top3 scores/graphs outside timed kernels. Then:

```
g++ -std=c++17 -O3 -Wno-unknown-pragmas -fno-tree-vectorize \
  -fno-tree-slp-vectorize -ffp-contract=off verify.cpp -o verify
./verify /absolute/evidence/directory
python3 check.py standard /absolute/evidence/directory
```

Full validation checks every local FP32 score exactly via independent contingency
counts; separately reports deviation from binary64 lgamma mathematics. It replays
all RNG-generated orders/acceptance using a permutation representation, finds all
4,500 node optima/parent sets independently, checks every DAG and top3 distinct
accepted graphs. Source CPU comparisons still use the unchanged absolute1e-3
predicate; independent source-FP32 expectations are exact. FP32 recurrence can
differ from binary64 truth by more than 1e-3 (fixture max .00131199); this is
reported, not fixed by FP64 production or hidden by a relaxed tolerance.

`cmake -S . -B <owned-build-dir> -DBN_BUILD_TESTS=ON` builds main and accuracy.
`python3 check.py cli /absolute/main` tests ten invalid CLI/output-path cases
without launching another expensive workload. SAN runs the complete fixture
suite plus production negative guards. Private gates.sh/run-standard.sh record
exact flags, logs, managed session/PIDs, real exits, checksums and checkpoints.
