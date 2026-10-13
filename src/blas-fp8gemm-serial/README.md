blas-fp8gemm serial reference
============================

The authority is `../blas-fp8gemm-cuda/main.cu` and `helper.h`. This is a
plain C++17 implementation of the entire matrix product with E4M3 input
storage, FP32 FMA accumulation, per-tensor FP32 scales, alpha/beta epilogue,
and nearest-even BF16 output. Every output is written from actual input
dot products; identical encoded rows share the same dot within one call.
The source analytical checker compares every computed BF16
output to K using its original relative tolerance 1e-2*(abs(K)+1).

CUDA stores A as column-major K x M and transposes it, B as column-major
K x N, and C/D as column-major M x N. Accordingly A[row*K+p] and B[col*K+p]
produce D[col*M+row]. The input fill is exactly 1.0 (E4M3 code 0x38), C is
zero, alpha=1, beta=0, and scales are 1. Source initialization is constant
and uses no random seed. An E4M3 decoding table is built during setup; the
timed GEMM checks all encoded rows for exact equality, reads actual input codes
and computes their ascending-K FP32 FMA dot on every call. Identical rows share
that result; nonuniform rows retain the general full-dot implementation. No
analytical K replacement and no cached result across repeats are used. Nonzero
beta reads each distinct C value and applies its own BF16 epilogue. Timings
include equality scans, real decode/dot work and output writes; reported dense
TFLOPS is nominal dense-equivalent work, not physical scalar throughput.

`make` builds the host program. `make run` retains the original CLI `./main
100` and all six shapes in order:

| M | N | K |
|---:|---:|---:|
| 16384 | 8192 | 1280 |
| 16384 | 1024 | 8192 |
| 16384 | 8192 | 7168 |
| 16384 | 3584 | 8192 |
| 8192 | 8192 | 8192 |
| 16384 | 16384 | 16384 |

`./main <repeat>` accepts any positive integer repeat count without
changing dimensions. It performs one full untimed warmup, then every
requested GEMM in a steady-clock timed region, and finally verification.
Allocation, input initialization, lookup setup and checking are untimed.
GPU-specific timing labels are renamed to `Average serial FP8 matmul ...`;
dimension and verification lines retain source formatting. Throughput is
calculated from actual elapsed time and the complete 2*M*N*K arithmetic
count. Invalid arguments, allocation errors and failed checks return 1.
Nonfinite output is explicitly rejected by the checker.

`make smoke` builds/runs the separately named `smoke_fixture` with repeat
2. Its six (M,N,K) triples are (13,7,1280), (7,3,8192), (5,11,7168),
(3,9,8192), (8,5,8192), (2,3,16384). It retains all standard K depths with
bounded M/N. This fixture is for tractable CPU smoke testing; no source data
is missing, and this fixture does not prove standard-run completion. The
standard executable has no fixture switch or implicit size cap.

`make check` tests all 254 finite E4M3 codes, both NaN encodings, all 65280
finite BF16 codes, halfway rounding, neighboring FP8 values, signed zero
and saturation. A separate exact integer/double outer-product oracle and
numerical BF16 nearest-even oracle check 39 GEMM cases: 32 nonuniform
rectangular matrices with alpha/beta/scales, one subnormal case, and all
six uniform K depths at M=2,N=3. The oracle does not call the implementation
to obtain expected dot products or rounded output values.

`python3 verify_cross.py` attempts the existing CUDA binary with the same
standard dimensions and reduced repeat=1, using repository runtime rules.
It does not clean/build another worker's sibling, or write shared verifier
logs/database. Exit 2 means cross verification is unavailable or pending.
A smoke fixture and a standard GPU run cannot be compared as equal tasks.
After the standard serial run completes, pass its stdout path as
`--serial-output <path>`; the script then requires all six standard GPU
verdicts and identical deterministic shape/verification lines as well as
the repository's comparison checks.

Portability note: cuBLASLt uses an unspecified heuristic/tensor-core
accumulation order with FAST_ACCUM=1. The serial reference uses deterministic
sequential FP32 FMA. The standard all-one products and K<=16384 accumulate
exactly in FP32, and every standard K is exact in BF16. General cancellation
or non-unit scaling could differ from GPU ordering; nonuniform host tests
use binary-rational fixtures with exact sums and independently check them.
No GPU bitwise agreement is claimed without execution evidence.

The complete standard CPU workload requires trillions of multiply-adds per
shape sweep and 100 sweeps plus warmups. See manifest.json and the local
checkpoint for the actual standard-run attempt, remaining validation and
logs. Bounded PASS results are not a standard workload PASS.
