# Plain serial LDA E-step

Original Copyright2021 Jisang Yoon, Apache2 license in LICENSE. This port repairs
the OMP-derived zero-only team/lane translation. It is a variational topic-model
E-step, not a generic eigenproblem/solver. Kernel/header/main changes define
complete logical-lane phases, safe CLI/finite/representation behavior and untimed
state evidence; no source energy/objective coefficients or FP32 precision change.

```
make
make run                 # ORIGINAL ./main 100
make accuracy source-main
./accuracy               # bounded source/math fixtures, no native100 job
./accuracy --full-shape  # one full-shape train+validation, explicitly NOT100
./accuracy --san-shape   # full allocation/boundary fixture, one inner iteration
```

Original native constants unchanged: 1000topics,10266words,500teams/rows,256lanes,
64 E-step iterations,100physical training calls then100physical validation calls;
no warmup. `srand(123)`/original FP32rand conversions and backward CSR generator
retained. The active current-host CSR covers5122columns from5143 through10264;
unused prefix/lastword remain unused, not manufactured extra work or dropped
requested words. Original integer `(end-beg)/num_topics` gamma initialization
retained deliberately. Inputs alpha/beta remain constant; gamma and sufficient
statistics/gradients/losses evolve/accumulate across ALLcalls without resets.
Validation retains the last training init flag (false at100, true atrepeat1).
All/mixed/zero-count validation masks, empty rows, multiple grid-stride documents,
duplicate columns, topics<lanes, lane/topic tails and allsourceEPS branches tested.

Plain C++17 host compiler only. Ordinary non-template kernel API replaces the
old template/offload indices; every logical lane's source reduction evaluation
is retained, not cached. `math.cpp` contains original FP32 Digamma polynomial and
ReduceSum LEFTFOLD bodies. CUDA uses a different warp reduction tree and does
not silently redefine this OMP-derived precision contract. These literal
redundant per-lane folds make the full CPU workload large; do not shorten it.

Original OMP has a shared phi read/normalization-write race, and OMP/CUDA lack
readiness between final Elog-vector writes and final loss reductions. The serial
operator completes all lane reads before normalization and all Elog writes before
loss reads. This is an explicit canonical intended operator, NOT a claim to
reproduce a particular undefined parallel schedule or measured GPU output.
Sequential team/document order defines duplicate-word additions and lock
acquire/update/release; default source columns/documents are disjoint. Original
invalid bool-byte0xff becomes ordinary true. Existing gamma vector supplies
defined zero initial evidence, overwritten by mandatory first init=true call.

`source_cpu.cpp` is separately copied original OMP math with dense topic traversal
and canonical phases, not the production kernel called twice. It evaluates a
pure source reduction once where every lane receives the same value; it is a
correctness control, NOT a production performance proxy. `source-main100` can
replay the entire original default state trajectory for raw-state comparison.
Production keeps every per-lane fold and all100+100 physical calls.

Independent test math uses long-double sequential probability equations and a
different digamma recurrence-to32/Bernoulli expansion, known Euler/harmonic/
single-topic/uniform/Dirichlet posterior formulas, FP32-rounding fixtures, mass
conservation and closed-form validation expectations. No oracle computes
production fields. Source comparisons require BITWISE equality; independent
ideal-math checks use fixed runbook1e-3*max(1,abs(math)), never retuned. Original
native prints timings and cumulative partial-loss totals only: it has NO coded
PASS threshold/tolerance, and this is not a complete global-LDA likelihood/M-step.

Optional `LDA_STATE_DUMP=/path/to/owned/prefix ./main 100` serializes ALL actual
persistent inputs/output fields after initialization/training/validation into
`.0.state/.1.state/.2.state`, outside the original timed intervals. `./accuracy
--check-full prefix` verifies actual RNG initialization, all full100 training
probability/count conservation and independent closed validation gamma/gradient/
loss formulas. Complete training-history equality is separately provided by the
full source CPU replay; no claim of an independent full100 ideal-history replay.
RNG bitmath check targets the original libc generator on this glibc platform,
not a portable substitute RNG. SAN uses bounded stage/full-array fixtures, not
all100 native calls. CUDA/OMP were read-only audited; no measured GPU-match claim.
