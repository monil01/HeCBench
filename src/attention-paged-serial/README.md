Paged attention serial reference
===============================

Build `make`, then run
`./main <batch size> <query heads> <head size> <max_seq_len> <cache blocks> <repeat>`.
Query and KV head counts are equal, as in the source driver. Supported head
sizes: 32, 64, 80, 96, 112, 120, 128, 192, 256. Each invocation runs FP32
with page size 16, then BF16 with page size 32, including source CPU checks.

`make run` keeps all four CUDA Makefile workloads unchanged:
8 32 128 4096 {128,1024,8192,131072} 100.
attention-paged has no entry in benchmarks.yaml; the unrelated attention
entry is not its contract. `make smoke` separately runs 2 3 32 65 7 2 and
1 2 120 33 5 2. Those runs are bounded smoke, not standard validation.

`make check` uses an independent dense long-double oracle, arithmetic BF16
rounding/decoding, analytical length-one/constant-value cases, RNG goldens,
all supported head sizes, nonidentity/repeated page mappings, partial final
pages and unused NaNs. `./accuracy <cache blocks>` additionally checks the
full standard 8x32x128 query and 4096 maximum length, for that cache count.
For example `./accuracy 128`. FP32 oracle tolerance is 2e-6 absolute and
BF16 is 1e-3 absolute; BF16 tolerates final ULP differences from scalar FP32
reduction order. The benchmark keeps source atol=1e-3 and rtol=1e-5.

Initialization is deterministic: per-element xorshift32 with state
1234 XOR flat-index, upper-24-bit uniform conversion, exact source low/high
affine fill, BF16 round-to-nearest ties-to-even, Box-Muller ALiBi slopes,
and srand(1234)/rand for sequence lengths and physical block tables. Query
scale is 1/sqrt(head_size); cache scale independently uses pow(head_size,-0.5).
Host transcendental results can differ slightly from CUDA intrinsics.

The v1 kernel reads packed K[physical_page,head,dimension/x,token,x],
where x=4 for FP32 and x=8 for BF16, and ordinary
V[physical_page,head,dimension,token]. It computes scaled QK plus ALiBi,
stable softmax with denominator exp_sum+1e-6, then the weighted V sum.
BF16 rounds normalized weights to BF16, rounds each weight*V product to
BF16, accumulates in FP32, and rounds final output to BF16. QK accumulation
and softmax use FP32 in both modes. GPU vector/reduction-tree order is
replaced by increasing-index scalar loops. No partitioning, block-sparse,
or grouped-head modes are exposed by this source driver.

The source CPU self-check differs from the kernel: it uses unpacked key
indexing, no denominator epsilon, and FP32 weights/products even for BF16.
source_reference preserves those differences; it is not the independent
accuracy oracle. The benchmark retains shape/block-size/timing/PASS/FAIL
labels and mismatch reporting. Numerical FAIL still returns zero, as in
the source. Additional finite-value checks prevent the source's NaN
comparison loophole; nonpositive dimensions/repeat and unsupported heads
are explicitly rejected instead of continuing into uninitialized output.

For memory portability, only physical pages named in the block tables are
materialized. The source's independently initialized K and V raw buffers
are identical (same flat index/scale/seed), so one backing array represents
both layouts. Each materialized value uses its original physical-page
global index, including uint32 RNG wrap at indices above 2^32. Unreferenced
pages have no observable reads and need no backing allocation. The full
standard block-table count and IDs are retained; no standard arguments or
logical cache values are reduced. All materialization is outside timing.
This bounds storage by at most batch*ceil(max_seq_len/page_size) pages,
instead of allocating roughly 64 GiB of duplicated caches for the largest
default. Arithmetic fixtures also use the shared raw-buffer interface.

Steady-clock timing covers exactly repeat full attention computations;
initialization, workspace allocation, and reference validation are outside
the timed region. No warmup is added, and repeated outputs are recomputed.
No cached answers, GPU runtime, concurrency, SIMD intrinsics, or external
libraries are used. Source attribution is retained in NOTICE.md.
