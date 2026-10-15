# Chi2 serial

`make && make run` uses the original OMP/CUDA standard:
`./main 4000 400000 2000 2000 256 1000`. Arguments mean individuals, SNPs,
case rows, following control rows, logical block width, physical repetitions.
The 1,600,000,000 input bytes are generated row-major by the original
`mt19937(19937)` and `uniform_int_distribution<>(0,2)`, encoded as ASCII.
There is no external dataset. Uniform projection depends on the host C++
library; validation records the actual input SHA256 and tests the libstdc++13
multiply-high/rejection mapping independently.

`chi2.cpp` executes each original logical block/lane, guards tail lanes, reads
all case/control genotypes, and performs the source FP32 expected-count and
three-category summation in source order. Every repetition executes the full
kernel in a separate translation unit (no LTO). No statistics/results are
cached. Counts start at one per category; **target totals start at one again**
before summing those counts. This extra pseudocount is intentional source
behavior, not textbook Pearson chi-square.

For already-smoothed counts `a,b`, let `A=sum(a), B=sum(b), P=A+1, Q=B+1`.
The source's exact mathematical statistic is
`sum((Q*a[p]-P*b[p])^2 / (P*Q*(a[p]+b[p])))`.
For ordinary smoothed Pearson `V` (using A,B rather than P,Q), it equals
`A*B*(P+Q)^2/(P*Q*(A+B)^2)*V + (A-B)^2/(P*Q*(A+B))`.
Thus proportional unequal groups need not give zero and scaling is not
homogeneous. E.g. `a=(1,1,1), b=(11,11,11)` gives `25/136`, not zero.

The local unchanged copy of original `chi2-cuda/reference.h` omits the extra total
pseudocount. It remains the native self-check, with its original absolute
`1e-4` threshold. Balanced standard data agree; unequal-group runs can
legitimately print `FAIL` and exit 1 despite exact target-source agreement.
NaN/Inf are rejected, not silently passed. Invalid CLI arguments fail before
allocation. Non-0/1/2 input bytes are ignored by the source classifier.
Smoothing prevents zero denominators. Source integers must not overflow;
unsupported overflowing dimensions/groups are rejected. Very large counts
can lose FP32 integer/product precision: the source is preserved, not
upgraded to double, and no blanket ideal-statistics accuracy is claimed.

The source CPU helper and production build use the owned `reference.h` copy,
not a sibling CUDA directory or accelerator headers. This standalone packaging
repair was made after the completed original1000-call run; the original frozen
binary/logs/exits/capture are retained. The header is byte-identical and the
numerical kernel/driver/capture are unchanged. Rebuilt local/isolated targets,
bounded native/SAN and full existing-capture checks validate the packaging
change; no second1000-call native run or new timing measurement is claimed.

`make check && ./check` tests literal target-source CPU agreement, the actual
bundled CPU helper, independent row-major counts, exact unsigned-128 rational
math, unequal groups, zero groups, tails, symmetry, source-vs-Pearson and
scaling identities, RNG recurrence and native failure detection. CPU source
copies and rational math are test-only; neither supplies production results.
Standalone CMake builds `chi2-serial` and `chi2-serial-check`.

Optional `CHI2_DUMP`, `CHI2_ORACLE`, `CHI2_PROGRESS` are verification-only.
Capture stores the entire actual input, first complete column state, then a
lossless change bitmap plus every changed state for **each** actual call,
and final native-reference outputs. All six counts and each FP32 output are
compared every call; unchanged-state encoding is not a production cache.
The observer is outside measured computation; actual state-export overhead
remains in real measured kernel time. Production never reads oracle values
as results. Standard expected capture size is 1,662,806,100 bytes plus a
12,800,072-byte source/math oracle. `check --standard capture oracle` decodes
all calls, validates every field and work receipt, and independently recounts
all actual input bytes. `--prepare new-oracle` streams **binary** original-size
input to stdout (pipe to SHA256, never a terminal); it is an untimed source/
math oracle pass, not a reduced native benchmark. The only native standard
remains all 1000 physical calls. GPU execution is unavailable; GPU parity is
not claimed. Source auditing and CPU comparison are explicitly CPU evidence.
