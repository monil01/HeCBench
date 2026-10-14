# Observed original-scale source limitations

The original `./main 22 100000 1000000` was executed completely: seven batches,
1,000,000 trajectories and200,304,000,000 proposals. No reductions/cached work.
Its original ordered FP32 host fold prints:

```
mean_vars: 1484.987061    var_vars: -6454.000000
mean_maxs: 93.207481    var_maxs: 48.725586
```

Independent extended-precision statistics of ALL actual saved records are:

```
mean_vars = 1482.5886554852294922
var_vars  = 648.5681378899811195
mean_maxs = 93.20191
var_maxs  = 46.04431435190000001
```

The native values reproduce the source FP32 addition/product order exactly.
The negative variance is NOT a mathematically valid population variance and
must not be presented as a full statistical-accuracy pass. This is inherited
accumulation/cancellation error, not repaired by widening precision, clamping,
changing the workload or changing tolerance in this source-compatible port.
The reference is qualified for its documented source semantics, not an ideal
high-precision population-statistics contract.

All million records are finite, obey source bounds, and reconstruct the source
FP32 printed summaries exactly. Source replay of47 trajectories spans EVERY
batch, seed wrap and tail, retaining prior-batch conflict history; this is NOT
claimed as a full-million source replay. Additional120 complete trajectories
and individual RNG/barrier/transition/reward phases are checked separately.

Original duplicate-proposal races have no unique GPU result. This scalar port
defines ascending-lane operation order, initial conflict zeros once, saved-mark
decrements and sequential increments. Duplicate events can create extra tokens;
no ideal Petri-net conservation, hardware-race parity or measured GPU agreement
is claimed. See README and source comments for the remaining portability rules.
