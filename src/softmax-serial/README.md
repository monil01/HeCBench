# Serial softmax (ordinary row kernel)

This is `softmax`, NOT `softmax-online` or `softmax-fused`. `make run` preserves
the original OpenMP workload `./main 100000 784 100`:78400000FP32 values and
100physical calls, with no warmup. Input is original srand2/rand()%13 in the
same row/column order. The original CPU reference runs ONCE AFTER timing.

Both original numeric bodies are retained token-identically after pragma
removal: per-row maximum, ordered FP32 left-fold of expf(x-max), then expf/sum;
the CPU reference stores expf values before the same FP32 normalization. No
frequency-count shortcut, tree/precision upgrade, fast-math flag, cached output,
hidden work cut, new templates, authored SIMD or threads are introduced.
Separate kernel translation unit/no LTO keeps all100external calls physical.
Copied MODELomp/ENABLE_FASTMATH parent CMake is replaced with strict host targets.
No measured GPU order/vendor-fast-math bit parity is claimed.

Original timing/PASS/FAIL lines and absolute1e-3 comparison are retained. NaN/
Inf and FAIL now return nonzero. CLI checks positive shapes/repeats and integer/
allocation-size overflow.1024-byte allocation capacity is rounded ONLY when
needed for valid tail shapes; NO elements/RNG draws/iterations are padded.
The legacy optional CUDA selector0or1 remains a compatibility ALIAS for this
ONE scalar OMP algorithm, not an assertion of implementing CUDA warp variant1.
Both3-argument and metadata4-argument CLI forms are tested.

`make check` runs162controlled cases/6358432checks: multiple rows, lengths1..8193,
constant/equal/asymmetric/large finite logits, underflow, dominance, row tails,
exact representable shift invariance, canaries, source-safe in-place rows,
known weights1:2:4 and one million independently generated glibc seed2words.
Independent long-double log-sum-exp uses the unchanged absolute1e-3; the added
probability-mass bound is the runbook default1e-3. The retained FP32 left fold
has measurable error on long dominant8193-column rows: maxabs0.000405804,
mass error0.000426229 in fixtures, both within those unchanged bounds. This
is not a claim of perfect normalization for every arbitrary huge row length.

Optional `SOFTMAX_STATE_FILE` captures ALL actual input, final output and native
CPU-reference fields (940800024bytes at the original shape), outside timing.
`./accuracy --check FILE ROWS COLS REPEAT` checks exact shape/header/length,
EVERY actual RNG/cast and source-reference/output bit, plus independent
categorical partition-function probabilities for native0..12 input and mass.
The13-category oracle is TEST ONLY, never production work replacement. Source
comparison and independent mathematics are separate; source replay is once per
final row, not a second100-call timing run.

ASAN/UBSAN/float-cast-overflow/leaks cover fixtures, bounded native+actual fields,
and FULL100000x784 shape withONEcall plus all actual fields. This is NOT a
100-call sanitizer claim. Standalone CMake/CTest, metadata/legacy aliases,
invalid CLI/allocation/I/O and malformed-artifact rejection are checked.
RNG bit equivalence is qualified to the local glibc source contract, not every
libc. No external dataset is required.
