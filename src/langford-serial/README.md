# Planar Langford serial reference

Build with `make`; original `make run` executes `./main` without arguments.
The exact source standard is n=7,8,11,12,15 once each, not a single configurable
order. Like the original, all command-line tokens are ignored (even --help).
No external input or RNG is required. Known results are validation only; every
result is computed by the original two-plane open/close DFS.

All4096 logical teams and4 lanes/team execute sequentially, retaining original
hash modulus16383, repeated prefix traversal, extra physical lane16383, child
stack order, bit packing, reversal prune, every solution and final sorting/dedup.
No frontier cache, generic permutation/eigensolver/library replacement, reduced
work, authored SIMD, threads or offload. Original compile-time templates retained.
Result capacity remains100million entries. Allocation failure and capacity
overflow return1 safely rather than dereferencing null or compacting beyond the
buffer. Otherwise original MATCHES/MISMATCHES labels and exit behavior remain.

All search arithmetic is exact int8/int32/int64. Hash arithmetic is explicitly
unsigned modulo2^64 so larger packed orders do not invoke source signed overflow;
all default hashes equal the original source expression. Unused packed padding
is initialized, with no change to actual solution bytes. Source packed n range
is1..31; default orders through15 are fully audited, not an exhaustive test of
every possible order through31. Source comments about excluded3/4 and distance
notation are historical; private small fixtures test the actual code semantics.

Known default unique counts:0,4,16,40,194. Native has no separate PASS label;
MISMATCHES still returns0 as in source, so verification must inspect counts and
labels, not exit alone. GPU runtime parity is not claimed; complete OMP/CUDA and
available original upstream GPU source were audited read-only. Private full
CPU-source comparisons and independent distance/crossing-graph/exhaustive
pair-placement proofs are maintained in the coordinator's private porting logs.
