# BSEARCH serial host reference

Original **`make run` -> `./main 8388608 100`** is unchanged. Four source methods
perform100physical passes each over2*aSize queries:6,710,886,400query searches
for nativeaSize8388608,zSize16777216,N=aSize-1. No generic library search,
closed-form production, cache, repeat/data/precision/tolerance cut or authored
SIMD/thread/offload. Separate kernelTU/noLTO keeps all400externalpass calls.

Source1 bisects [low=0,high=N] using z<a[mid] vs low=mid. Source2 uses bit-OR
descent and explicit r<N guard. Source3 clamps only the *load index* w=min(r,N),
not the result r. Source4 uses the same bounded loads but publishes startingk
once per256-lane logical team on every call. All original comparison/tie rules
and per-query bitcount work remain. Old serial4 hoistedk across all repeats;
restored perteam/percall setup. The original CUDA template kernels and OMP
timing-wrapper templates are retained, not a new generic template framework.

Valid sorted-query domain is a[0]<=z<a[N]; result is the last qualifying interval
a[r]<=z<a[r+1], including rightmost equal ties. This is NOT genericlower_bound.
Outside that domain methods deliberately differ: on a=[0,1,2],z=2, outputs
1,2,3,3; on z=NaN, outputs1,0,0,0. They are characterized, not normalized or
claimed valid interval indices. No array-tree reorder: ordinary sorted table.

OMP's requestedteamfloor omits a partial final team, while CUDA uses ceil and
an early inactive-lane return before a barrier. The serial4 publishesk before
tail guards, so all valid queries are processed safely. Native querycount is
divisible256, so native work/branch semantics are unchanged. Tail policy is
documented rather than pretending to reproduce undefined partial GPU barriers.

## Inputs, types and native verification

Source srand2/rand()%N, no externaldata or new RNG draws. a[i]=(Real_t)i and
querycount2*aSize unchanged; all3posix_memalign allocations retain1024alignment.
DefaultFP32 is exact for native8m integer keys. Original Real_t=double override
also builds and is tested, not substituted for default. Verylarge float tables
beyond2^24 do not satisfy the original 'strictly ascending' comment; no precision
upgrade hides this source limit. CLI prevents zero/negative/overflow/N=0 and
originalint query-loop overflow. Valid-input sourcework is unchanged.

Inherited serial defaultDEBUG remains enabled (also in host CMake). Its
interval predicate and clear-to0xFFFFFFFF behavior remain; invalid-index
diagnostics now avoid OOB and failures return nonzero. Original prints four
Average device execution time lines and no PASS marker; do not invent one.
Metadata's smaller16384/1 is an extra gate, not the standard replacement.

Optional BSEARCH_STATE_DIR captures inputs once and allfour actual result
arrays **before DEBUG clears them**, plus final full cleared state. Evidence
is771752320bytes (~736MiB) at standard shape, under4GB, no subsampling or huge
duplicate inputs. I/O is outside timing. Six frames state-0..5.bin:8uint64
magic0x42533131/version1/phase/aSize/zSize/repeat/realbytes/indexbytes; phase0
holds all a,z, phases1..4 each allsize_t results, phase5 final clearedsize_t.
No evidence environment means no I/O; failures return nonzero.

## Independent accuracy and source controls

`make check` checks346sortedtable cases,51,928source/method/type point checks,
25,536independent valid-interval checks. Exhaustive nondecreasing arrays2..7
with0..3values cover duplicates/ties, plus power/nonpower lengths and adjacent
floating boundary values, NaNs/infinities/sentinel characterization, and query
tails0/1/255/256/257/513. Both sourcefloat and doubledtypes are checked.

Source CPU control directly replays each method's original branches/OR/clamped
loads. Private audit mechanically compares query operations to original CUDA.
It is NOT called independent math. A separate exhaustive linear interval
definition validates arbitrary small sorted/duplicate tables. For native data,
validator first proves every actual a[i]==i/queryRNGbit/value, then derives the
identity-table rank for every actual query and validates original inequalities.
That certified closed-form oracle is TEST-ONLY; production still searches all
100passes. Allfour complete result arrays and final DEBUGclear are validated.
An independent31word additive glibc RNG with Park-Millerseed2/warmup310 checks
all16777216raw draws and exact querybits, not merely stdrand replay.

```
make -C src/bsearch-serial main accuracy check
python3 src/bsearch-serial/check/gates.py .porting-state/porting_logs/bsearch-serial/root-gates
# Existing fullactual evidence, NOT another native:
src/bsearch-serial/accuracy .porting-state/porting_logs/bsearch-serial/standard-state 8388608 100 4
```

66prerequisite gates include standaloneCMake, SAN/leaks, float/double native
and actual-state checks, CLI/kernel guards, alignedalloc failures, I/O guards,
allfourresult/clear/input/schema/trailing/truncation rejection. Test-onlyfault
wrappers are not linked into defaultmain. One-shot check/run_standard.py keeps
the original foreground managed run, real exits, frozenhashes and automatic
allactual source/math/RNG validation. Root reviews/stages/commits; no physical
GPU run is claimed. No source license file/header was present to invent/copy.
