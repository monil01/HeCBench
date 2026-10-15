# MergePath plain serial reference

Original Georgia Tech GPU MergePath by Oded Green and Rob McColl; COPYRIGHT
retained. Build make; exact original standard make run = ./main 100000 100.
CMake builds main and merge-accuracy. No GPU/runtime dependency or new templates:
existing original templates retained, no authored SIMD/thread/offload code.

Four native types uint32_t,float,uint64_t,double, EACH100warmup AND100timed
merges, 800genuine regenerated pairs. Original C rand implicit initialseed1,
interleavedA/B draws and native32bit word layout, rejected values outside
source(min,max). Defined memcpy replaces aliasing wordwrites without changing
bits/draws. Original std::sort prepares inputarrays (including1024maxpadding),
NOT a merged-output replacement. No external dataset, RNGreset, workcache,
reduced repeats or generic merge/sort production algorithm.

All112global teams execute32logical lanes and flag/search barriers. Each
localteam executes128logical lanes, four strided loads perinput toK512shared
window, barrier, original perlane dyadic search and FOURcomparative outputs.
Lane127advances afterTHREEincrements (511combined, not512); all lanes finish
before next window. A wins comparisons on ties. Inputs/global/local partitions
and output arithmetic widths remain original; float/double are copied/compared
exactly, not approximated. Source timesections/countloops booleans are unused.

Explicit P1 fixes: no before-array A--/B--; equivalentzero-based loads. Original
unsigned~Ax negativeoffset intent expressed signed. Globalpredicate x==Alength
still permits A[x-1], so > not >=. Original dyadic search can leave its finite
diagonal with equalmaxpadding; clamp nextcandidate to[1,4lane+1], preserving
source initialguess/halving/predicates and all lane/load/output work. These are
real sourceboundary repairs, NOT claimed literal behavior of original UB.
SourceCPU reference applies the same defined P1 fixes, with independently
scheduled original bodies; independent cursor/partition/taggedtests separate.

Source writes extra outputs overlapping block/window ends and Cpadding. Serial
teams ascending define deterministic sourcewrite order; keep all that work.
First2N outputs validated independently, not only native weak halfoutputcheck.
Buffers need original1024padding. Supported native domain: equal nonempty
positivefinite arrays (float>FLT_MIN,double>DBL_MIN, integer>0) below maximum
sentinel; no arbitrary NaN/negative/sentinel-equal-input claim. Sorted input
precondition. Source floating lower sentinel is positive MIN, NOT -infinity.

StrictCLI rejects invalid/overflow/zero length or runs; requires32bit signed
combinedindex representable. Unsupported launch/nonempty dimensions fail
explicitly. Original native stdout/errors/PASS and source timedkernel region
retained; native tests only firstN order, independent tests cover full2N.

Optional MERGE_STATE_DUMP writes everyactualsortedA,B,full2NC,all226partition
entries with header type,size,run,timing,blocks,threads (sixuint64). Outside all
sourcekernel timers. No default dump/no production oracle. Full native dump
contains800records and all320millionactive arrayvalues. Original100repetitions
performed in both warmup and timed types, not inferred from a usage-onlyrun.

make check / CTest tests exact independent stable cursor/order/multiset, all
partitions, tagged A-before-B/withininput stability, 24small/tail lengths,
grids1/2/7/112, disjoint/interleaved/tied/allequal cases, all4full100000types.
No numerical tolerance needed/widened: exact bits and integer partition math.
GPU unavailable: originalCUDA read-only audit, no executed GPU-match claim.
