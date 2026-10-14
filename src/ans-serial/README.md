# MULTIANS: plain serial source reference

Original algorithm/library: André Weißenberger (2017–2019), LGPL-3.0; LICENSE
and source attribution retained. Derived from ../ans-omp, audited against
../ans-cuda. No OpenMP/runtime/index stub, GPU toolchain, SIMD or concurrency.

`make` builds all eight .cc driver/library files into bin/main.
`make run` executes the ORIGINAL command `./bin/main 10`: 10 MiB per model,
seed5, 256 symbols, 1024 states, subsequences of four 32-bit words,128 logical
lanes; float lambda starts .1 and increments by the original double .16 until
2.5 (15 models). No warmup, repeats removed, input files or DVC data are used.
Original stdout header/model compressed-byte counts/timing preserved. There
is no original PASS label; success means all decoded bytes equal input and no
MISMATCH. Unlike original, mismatches also return nonzero. Strict CLI accepts
one positive integer MiB argument through the original defined int-product
range2047; malformed/trailing/overflow arguments are rejected.

All original stages remain: probability floor/normalization/frequency
correction, seed/discard RNG draws, priority-spread table, full symbol/state
encoder table, packed decoder table, tANS bitstream encoding, phase1 local
synchronization, phase2 seam convergence, phase3 count/exclusive prefix/scatter,
phase4 bounded decode, byte reversal and exact all-byte comparison. Preserve
the original mixed precision, notably std::accumulate(...,0.0f) rounds each
probability sum in FLOAT despite a double destination. Lambda promotion/order
and both intentionally discarded RNG draws remain untouched.

Phase1 uses persistent scalar state for every logical team/lane, prepares each
four-subsequence round against prior sync points, then commits all lane writes
at the barrier. Phase2 source lanes all have the same team-only seam index:
execute every redundant lane but stage identical writes to avoid races. Original
phase3/4 logical indices are ordinary full loops. No scalar generic-decoder
fallback is used in production.

Documented P1 safety repairs define shifts by32, unsigned masks, partial-word
flush and zero extension, guard last partial lane groups/block/next-sync, check
all seams, and pack decoder fields explicitly rather than violating aliasing.
The last output lane completes genuine zero-bit transitions at an exact final
subsequence boundary; if any missing transition needs bits it fails, never
copies expected input or invents payload. Empty/invalid codec configurations,
allocation failures and CLI errors are fail-closed. Original bitstreams,
including unused final padding, are checked exactly against source.

`make check` runs an independent test-only mathematical implementation, not
production twice as its own oracle: exhaustive inverse bijection of all
256x1024 encoder entries for all15 models; independent bit-at-a-time packing
and global-cursor tANS inversion; all-byte four-phase roundtrip; independent
global bit-walk sync points and symbol-count prefixes for EVERY subsequence.
300 fixtures cover tiny inputs, word/group/block boundaries, uneven tails,
zero-bit symbols and both128/512-subsequence seams. Invalid API cases are
checked explicitly. `accuracy --full existing_directory` performs the same
independent validation at the FULL original10MiB for each model and writes
exact artifacts: uint64[4] {outputbytes,compressedwords,firststate,firstbit},
256 uint64 frequencies,1024 packed uint32 decoder entries,compressed uint32
words,decoded bytes restored to original order. Native endianness, no padding
in the artifact header. These are validation artifacts, not cached workloads.

CMake builds ans-serial and ans-accuracy with a plain host compiler and CTest.
The private original-source CPU reference uses a distinct reverse-lane logical
schedule and unchanged source encoder/RNG/table libraries. Original decoder
undefined tail/shift/race behavior is specialized explicitly; it is not a claim
that undefined GPU intermediates have a unique portable result. CUDA unavailable:
read-only full source audit, NO measured GPU-match claim.

Only the actual synthetic driver contract is certified. The unused
generate_distribution_from_buffer helper's frequency/symbol sorting policy is
retained as source, not advertised as a validated sparse external-data codec.
