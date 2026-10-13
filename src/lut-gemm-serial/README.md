Serial LUT-GEMM benchmark

`make run` retains `./main 1 100`: M=1, K=4096, N=16384, INT8/INT4/INT3,
group size 128, one warmup and 100 measured calls per bit count. CLI case 0
uses K=1024; case 1 uses K=4096; every other option uses K=12288. N=4*K.
All data is generated; no external input files are needed. Each input,
binary-weight and coefficient generator separately resets srand(123).
Random floats use sign draw, magnitude draw, magnitude draw in source order.

All stages are implemented: +/-1 signs and packed bit planes, grouped bias
and alpha, float dense reconstruction, FP16 input/dense conversion, parsing
of coefficients to half, actual 256-entry octet LUT construction, bit
extraction/lookup, bias and bit-plane accumulation, FP16 products/additions,
output clearing, accumulation across K tiles, dense baseline, reported mean
absolute error, warmup and min/max/mean latency. The active bias path uses
32-element tiles; the no-bias 64-element path is implemented and tested.

Software IEEE binary16 conversion and arithmetic preserve each source half
operation's rounding. LUT initial patterns and staged sign-bit expansion
are retained rather than replaced by an ideal dot product. Ascending K tile
order makes source unordered half2 atomic updates deterministic. No GPU
headers, libraries, threads, intrinsics or custom templates are used.
Signs are stored as exact signed bytes in [column][bit][K] layout instead
of strided float +/-1 storage; all signs, packed words and dense values are
actually generated. This changes storage cost, not generated values.

The original dense baseline has a layout discrepancy: reconstruction stores
weight[n*K+k], while cuBLAS OP_N uses leading dimension N, i.e. weight[k*N+n].
That original buffer interpretation is intentionally retained. Host baseline
performs deterministic FP16 FMA accumulation; vendor reduction order cannot
be replicated without cuBLAS. Its reported mean Error is a real diagnostic,
not expected to be zero and not used as a fabricated correctness PASS.

An independent scalar decoder verifies LUT output exactly, using arithmetic
frexp/ldexp half quantization rather than production bit conversions and
rebuilding each requested signed octet expression. Memoization only avoids
repeating identical scalar reconstructions; it does not invoke the LUT
builder or kernel. All output values are checked before and after timing.
`make check` adds analytic positive/negative/zero cases, bias/no-bias and
group-boundary coverage, packing/dense/parser tests, every half encoding,
rounding boundaries, arithmetic primitives and original baseline layout.

`make run-smoke` is a distinct main-smoke compiled with LUT_GEMM_SMOKE_ONLY,
K=128,N=512, group 128 and three measured calls for each bit count. It never
alters standard main dimensions or arguments and does not prove standard
100-repeat completion. Real steady-clock timing includes output reset and
all LUT/matvec stages, excludes setup/dense baseline/oracle, and retains
source output labels. See private manifest/checkpoint for actual runtime
and CUDA availability. Source attribution is retained in LICENSE.
