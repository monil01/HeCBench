# Serial AtomicReduction

`make run` restores the original no-argument defaults:52,428,800int32 values
and100repetitions, not the prior1,048,576/2smoke recipe. The complete source
workload has100warmups followed by4block-label cases128/256/512/1024, each
with5unroll factors1/2/4/8/16and100physical calls. Total2,100calls and
110,100,480,000integer input contributions at the default divisible length.
Each original OpenMP numeric loop is retained in a separate host translation
unit, without LTO, so warmups and repeated calls cannot disappear as dead
inlined results. No generic reduction/library/cache/SIMD/threading is authored.

Source initialization remains implicit C-rand seed1 and `rand()%2` with the
original integer checksum. Original labels and float bandwidth formula are
retained. These are host scalar reference reductions, not measurements or
emulation of GPU atomics, launch geometry or device bandwidth. CMake is a
standalone host C++17 build. Original AMD/MIT notices are retained in source
and LICENSE. Added strict positive arguments, allocation/capture failures and
nonzero FAIL status do not change valid source work or integer arithmetic.

Important source limitation: unroll factors2/4/8/16sum only
`floor(length/factor)*factor` values. Remainders are deliberately NOT added;
the source self-check can FAIL on non-divisible lengths with nonzero tails.
The original default is divisible16and every variant consumes all data.
No CUDA out-of-bounds tail behavior or zero-grid equivalence is asserted for
small/non-divisible diagnostic inputs. Block/thread labels are preserved from
the OMP driver, not a claim of actual serial threads or arbitrary CUDA layout.

`make check` tests1,806arrays across every length0..257, bounded signed and
binary patterns, all5unrolled loops, repeated calls and input canaries. Source
agreement is checked with literal original loop bodies; independent math uses
wide balanced-tree addition and exact consumed-prefix cardinality. glibc RNG
recurrence is checked independently; C rand is not cross-libc portable.

Optional `ATOMIC_REDUCTION_STATE_FILE=/new/owned/file` records ALLactualinput
values, the native checksum, the final warmup result and every20reported
variant/block result, outside timing. Default209,715,308bytes. Checker:
`./accuracy --check FILE 52428800 100` reconstructs all52,428,800sourceRNG bits,
checks every input, all21actualresults against original loop bodies replayed
once per immutable method and independent wide prefix counts, and validates
exact schema/length. No tolerance, sampling, hash-only or generated replacement
of actual observations. Earlier overwritten per-call sums are not all captured;
all2,100original calls still execute. Full-shape sanitizer testing with ONE
repeat and all actual artifacts is distinct from a full100-repeat sanitizer run.
