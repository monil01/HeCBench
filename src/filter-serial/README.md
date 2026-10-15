# Plain serial shared-memory filter reference

Preferred clean OpenMP source workload100000000 256 100, not the inherited
100000 256 3. This is its shared-memory filter family; it does not claim a
reimplementation of CUDA-only filter2/cooperative-groups behavior.
Each call resets the global count, then each logical team initializes its
local count, loads/predicates valid lanes and assigns local ranks, publishes,
reserves a global span through the leader, publishes, and stores true lanes.
These source phases/barriers are explicitly serialized, not replaced by a
generic sequential filter or cached predicate/prefix. All100calls remain in
their own kernel TU/noLTO. Scratch allocation and one call-counter increment
inside timing are disclosed scalar overhead, not GPU performance.

Teams/lanes are visited ascending, selecting one deterministic legal atomic
ordering. GPU ordering is not promised: original native correctness tests the
positive multiset after sorting. Input/source CPU order is preserved exactly
under this selected scalar schedule. Both original full prefix sorts and the
separate host reference scan still physically execute after timing. Source
seed19937/mt19937/stdshuffle and three n-element vectors are retained. Shuffle
order is qualified to the selected standard library, not every platform.
The source input range -floor(n/2)..ceil(n/2)-1 is a permutation; mathematical
positive output cardinality is ceil(n/2)-1 and sorted result1..ceil(n/2)-1.
Independent exact range/bijection/membership checks cover every actual word,
alongside full original-source initialization replay and CPU-prefix comparisons.
Fixtures independently define rank by all prior predicates, test repeated
counter reset, duplicate/extreme/negative/zero values, tails/block sizes and
canaries/untouched suffix, not production called again for expected answers.

Make all accuracy; make run. Standalone CMake builds filter-serial/filter-accuracy.
accuracy runs fixtures; accuracy --standard FILE checks original full data;
--capture FILE accepts bounded actual snapshots. ASan+UBSan can compile either
main/kernel/source_cpu or accuracy/kernel/source_cpu. Positive integer guards,
int64 block/index arithmetic, allocation and I/O/failure status define errors;
valid original predicate/count/exact native equality are unchanged. No precision
or tolerance is introduced. Logical block size is honored, not ignored.

FILTER_CAPTURE exclusively writes a host-endian frame: six uint64 fields
(magic,n,blocksize,repeat,actualcount,actualphysicalcalls); every actual input
int32; actual pre-sort output prefix; actual physically sorted output prefix;
two uint64 flags confirming full sorted native/CPU and pre-sort CPU bit equality.
Full original800000056bytes. Actual CPU fields are represented by corresponding
production fields ONLY after entire actual byte comparisons. No expected-data
generation, sampling or production input from evidence. FILTER_COMPARE compares
every actual header/input/prefix/sort/footer byte in another native run without
another large capture. Evidence is outside the source kernel clock. Only final
prefix states are captured, not100intermediates or undefined/unused output suffix.
FILTER_TEST_CORRUPT is a diagnostic native-failure hook. Original CUDA provenance
notice and repository OpenMP BSD notice are retained. No GPU ordering, mask,
atomic instruction, globalaggregate family or hardware timing match is claimed.
