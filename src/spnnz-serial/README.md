# SPNNZ serial

Scalar semantic reference for the original opaque `cusparseSnnz` call. This is
not a reconstruction of its internal kernel, scheduling or reduction policy;
no GPU run/parity or performance comparison is claimed. The unchanged
`utils.h` is from `../spd2s-cuda`; `LICENSE` is the repository license.

## Original work

```
make
make run
# Both original commands, not alternatives:
./main 20082 20082 150616 1000
./main 41490 41490 17590850 1000
```

Each case constructs one full dense FP32 matrix with the literal source helper:
FP32 ranks `(float)i`, `srand(123)`, descending `rand()%i` shuffle (including
the final draw at i=1), then `srand48(123)` and one `drand48()+1` only per
eligible rank. Rank/threshold FP32 rounding and host-libc RNG are preserved.
No fresh input is generated between calls. Every one of the 1000 physical calls
scans every dense element and recomputes the full count array and total; there
is no cached count/sparse shortcut in production. GCC `noipa,noinline` keeps
the call opaque to interprocedural invariant hoisting, like the vendor call.

The [NVIDIA legacy Snnz contract](https://docs.nvidia.com/cuda/archive/11.5.2/cusparse/index.html#cusparse-lt-t-gt-nnz)
counts nonzeros per chosen direction and returns a total. The source requests
COLUMN, column-major `A[row+column*lda]`, with `lda=N`. Its allocation and
row-labelled native check agree for the square defaults only. CLI rectangles
are rejected: with the original allocation/lda/count-buffer combination they
are not a valid general rectangular contract. The count helper itself is
tested with an independent padded rectangular column-major fixture.

Counts and predicate are exact integers/`value!=0`, without a tolerance.
Original total and per-row native checks/stdout are retained, including the
original return0 on native FAILED. Validation runners must check stdout too.
Nonpositive repeats, invalid shapes, and total/int overflow domains are rejected.
Present source FP32 ranks are not exact unique integer ranks above2^24:
some requested nonzero counts can differ from generated counts after rounding.
This is not silently repaired. The two standard thresholds have the requested
eligibility cardinalities, checked independently.

## Validation and capture

```
make accuracy test
cmake -S . -B /tmp/spnnz-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/spnnz-build -j2
ctest --test-dir /tmp/spnnz-build --output-on-failure
# Bounded example with a NEW capture pathname:
SPNNZ_CAPTURE=/tmp/spnnz-tiny.bin ./main 31 31 317 7
./accuracy --validate /tmp/spnnz-tiny.bin
# For both full Make commands, use an existing empty capture directory:
SPNNZ_CAPTURE_DIR=/tmp/spnnz-captures make run
```

Capture reads every actual input cell once. Observed FP32 +0 bits are implicit;
all other bits and their flat indices are stored verbatim. This is a lossless
encoding, not a synthesized expected input. Every count/total from every
physical call is stored without deduplication. Capture files are exclusive-create.
Sparse encoding/input I/O and output I/O occur outside the count timer. Capture
timing sums actual call intervals; without capture one continuous interval
surrounds the loop. Timer overhead remains; these timings are not GPU timings.

The validator regenerates all input bits with the byte-exact original helper
and implements the original host count loop. An independent integer-rank
permutation, RNG recurrence and IEEE ties-to-even bit construction checks
every input cell, every shuffle draw and every conditional value draw. It also
checks support order/uniqueness/bounds, rounded-rank eligibility cardinality,
permutation conservation and all actual per-call counts/totals against a
separate sparse-index histogram. Repeated outputs are checked individually,
not sampled, even though the input is immutable.

Independent RNG equations are tied to this host's glibc2.39 default state:
degree31/separation3 additive recurrence, Park–Miller seeding and310 warmups
([glibc random_r.c](https://raw.githubusercontent.com/bminor/glibc/glibc-2.39/stdlib/random_r.c),
[default state](https://raw.githubusercontent.com/bminor/glibc/glibc-2.39/stdlib/random.c)).
The 48-bit LCG and seed layout follow the
[GNU SVID RNG specification](https://sourceware.org/glibc/manual/latest/html_node/SVID-Random.html).
The validator checks these equations against actual libc outputs rather than
assuming that another platform's `rand` sequence is identical.

Fixtures exhaust every binary matrix through4x4, asymmetric column counts and
padding, zero/signed-zero/nonfinite/subnormal scalar predicates, tiny full
initializations and FP32 rank/value rounding boundaries. Nonfinite fixture
behavior checks this scalar predicate, not unmeasured vendor NaN policy.
No floating-point precision/tolerance upgrade, sparse-library replacement or
statistical-randomness quality claim is made. Full standard memory/time are
intentionally large; bounded fixtures do not substitute for the standard.
