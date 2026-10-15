# Serial CCS (Condition-dependent Correlation Subgroups)

Plain C++ host translation of `../ccs-omp/main.cpp`, audited against CUDA and
all six original CPU helpers. Production never calls a test/CPU-reference
implementation. Kernels and helpers are proper separate translation units.
There are no authored templates, SIMD intrinsics, threads or offload.

`make && make run` preserves the original full command and native comparison:

```
./main -t 0.9 -i data/Data_Constant_100_1_bicluster.txt -o ./Output.txt -m 50 -p 1 -g 100.0 -r 100
diff -Bb Output.txt ../ccs-cuda/ccs_constant_100_1.out
```

Make uses the original nonserial input path if it exists; otherwise it uses
the identical authenticated input in owned ignored `data/`, without modifying
nonserial sources. The original DVC archive is 56108 bytes, MD5
`838eacfcf0f945b7186e7ed7e25f1b1c`, from the repository's public DVC remote:
`https://hecbench-geekdude.s3.amazonaws.com/files/md5/83/8eacfcf0f945b7186e7ed7e25f1b1c`.
The extracted input SHA256 is
`16fa74c6aee2b9c4d76d5f25ba36038de10f93f18e660ec0a05df63162450587`.
No synthetic standard data is used or committed. The standard has 100 genes,
100 samples, 50 logical one-lane teams and **100 physical full-search calls**.
No source stage uses RNG.

Source FP32 mean/variance preprocessing and its nested exchange ordering,
three sign-based condition families, selected/complement Pearson correlations,
strict `wid > 10` and `gene_count > 10`, threshold comparisons, ordered greedy
augmentation, condition-dependence score, first-largest candidate selection,
Jaccard/overlap merge, and output gene-index mapping are retained. Source
defaults remain threshold 0, maximum 1000 capped to n, overlap 100 and format 0;
any nonzero integer format selects index output. The source repeat default 0
was undefined/zero-work, so a positive explicit `-r` is now required.

Necessary repairs are explicit rather than hidden algorithm replacements:

- Iterate every source team instead of the old zero-index stub.
- Write all three shared masks using the same `MAXSAMPLE=200` stride that
  their consumers use; original OMP/CUDA wrote at stride 3 and read undefined
  second/third masks. Unclassified zero-versus-negative entries and unused
  candidate storage are deterministically zeroed.
- Export selected candidate masks, not the last scratch candidate. The
  selected counts/scores now correspond to the exported masks.
- Bound/validate input shape and finite values, reject malformed CLI/zero
  repetitions, and exchange identifier pointers safely. Input IDs no longer
  overflow the source's fixed nine-character buffers or each other's buffers.

Isolated all-team, mask-stride, and selected-mask source CPU probes **all match
the authentic checked-in standard output**. No precision, threshold or output
tolerance was changed to obtain that result. No GPU is available: GPU source
audited only, not measured agreement.

Source qualifications are retained honestly: zero-variance Pearson is NaN
and fails the source strict-threshold test; it is not redefined as perfect
correlation. The source variance-array swap remains inside its coordinate
loop, so its exchange-sort behavior is parity-dependent outside the standard
even-D case. Source CPU identity/order is preserved; general odd-D descending
variance sorting is not claimed. The full standard has D=100 and is unaffected.

`make check && ./check` runs literal source CPU comparisons and independent
long-double raw-moment Pearson, mean, sign geometry, clique/augmentation,
count/score, merge and output-index mathematics. Tests include positive and
negative affine correlation, complement correlation, constant singular cases,
11-gene cutoff, odd/tail dimensions and MAXSAMPLE boundary, zero sign cases,
and a known partial-overlap union/deletion example. Test-only `source_cpu.cpp`
compiles pristine original CPU helpers read-only and a source kernel with the
same explicitly documented index/initialization fixes. It is never linked into
production main. Native output uses the original exact `diff -Bb`; independent
floating diagnostics use the runbook default `1e-3*max(1,abs(expected))` because
the source supplies no correlation-comparison tolerance.

`CCS_DUMP=/owned/path ./main ...` optionally records all actual parsed/sorted
FP32 inputs and gene-index mappings; selected and scratch masks/counts/scores;
post-merge fields; actual dynamic stage counters; and **every executed
correlation** with source-team/seed/family/width, full 200-bit sample mask and
both FP32 results. `./check snapshot.bin original-input` compares every actual
trace bit-for-bit with the literal source FP32 body and independently with
long-double covariance mathematics, and checks all full final states/output.
No production results are substituted or reused to avoid physical work.
When enabled, real chrono timing includes diagnostic trace append overhead;
it is not claimed to be uninstrumented performance. Dump serialization and
independent checking are outside kernel timing. An optional third checker
argument verifies actual native index-output bytes against independent
post-merge/index mathematics. Without CCS_DUMP, per-pair
trace storage is disabled. The default build does not enable LTO or fast math.

Standalone CMake builds both host targets and CTest runs bounded math/source
fixtures. Private logs hold data authentication, all failures, per-gate real
exits, full-standard capture, manifest and checkpoint. Root reviews/commits.
