# Cross: scalar source port

`make all check`; original `make run` is `./main 10000000 100` (same as
OMP/CUDA Makefiles and benchmarks.yaml). Both FP32 and FP64 execute all three
families100 times each:600 timed kernel calls, **no warmup**. No repeat cap,
analytical shortcut, reusable computed result or input reduction. All five
source arrays a/b/o/o2/o3 are separately allocated and retained until every
final field is checked/captured before free; outputs are not overwritten by
later families. Separate production TU and no LTO prevent call-loop removal.

`kernel.cpp` retains all three literal OMP source template bodies (only pragmas
removed). cross1 has direct strided component accesses; cross2 loads six
source per-row locals; cross3 retains those locals with fixed contiguous
indices. Source local variables are not an introduced cross-call cache.
All have base pointer**+3*row**, including nonunit component strides. CUDA
uses a grid-stride loop; its per-row bodies token-match these OMP bodies and
all original rows are executed. No authored SIMD, threads, GPU runtime or new
templates. FP32/FP64 typed multiply then subtraction are preserved with
`-ffp-contract=off`; no double/LD workaround in timed production. Timings
retain original label and float nanoseconds-to-microseconds factor.

RNG is exact original `default_random_engine(123)` with
`uniform_real_distribution<T>(-2.f,2.f)`, a[i] then b[i], restarted per type.
Source RNG is standard-library-dependent, not a newly specified portable
dataset. On this GCC13/libstdc++ host it is minstd_rand0 (a16807,m2147483647):
one canonical draw per float, two per double. Independent diagnostics use
64-bit modular arithmetic and separately derived typed canonical conversion,
including upper1 clamp, after reading actual GCC13 random.h/random.tcc.
They verify EVERY actual input element and interleaving. No external dataset
or synthetic/authentication substitution is involved; source-provenance
hashes include original sources, licenses, recipes, YAML and RNG headers.

No separate CPU reference exists upstream; native only compares the three
variants at absolute1e-3. `source_cpu.cpp` is a standalone component-major,
cyclic-index source-expression oracle with typed product temporaries and
subtraction, not a production call or variant comparison. The source mappings
are audited. Independent `check` additionally computes a LD determinant via
six signed permutations, all actual orthogonality residuals, Gram norm
identity, binary scaling and antisymmetry. Known basis/asymmetric/parallel/
zero/cancellation fixtures, executed scaled/swapped/in-place cases, signed/
zero/nonunit strides, guard bytes and lengths around256 boundaries exercise
all three genuine production families in BOTH precisions. No new templates
in diagnostic/reference code. LD is diagnostics only.

Native original variant comparisons and absolute1e-3 remain; stronger full
finite/source-bit comparisons are supplemental and fail nonzero. `check`
reports actual source-vs-LD errors/residuals separately: agreement is not a
claim that FP32 determinants are exact, especially near cancellation. Relative
error can be large for a near-zero result even when source absolute tolerance
is satisfied. Nonfinite/overflow math is outside generated finite[-2,2]
inputs; original `fabs(NaN)>tol` alone can miss NaNs, whereas supplemental
diagnostics require finite generated outputs. There is no GPU: manual/read-
only/token source audit only, no empirical GPU bits/performance claim.

CLI requires positive int n/repeat. Repeat accepts through INT_MAX. n is
bounded by INT_MAX/(3*sizeof(double))=89478485 to preserve BOTH original
signed `num_elems` and `size_bytes` domains. Huge accepted parser boundaries
are tested in a private renamed-main unit without allocating/running them.
Production stride3+ across multiple rows can alias writes; source parallel
race behavior is not claimed. Negative/zero stride fixtures use defined
single-row spans; contiguous in-place uses original prepublication loads.

## Full actual capture and budget

`CROSS_CAPTURE` is an existing owned directory; `CROSS_LABEL` identifies the
build contract. After timing/checks, all5 final fields per type are observed.
Raw all fields:1.8GB. Whole-byte actual output comparisons typically permit
sharing o/o2/o3, giving1.08GB payload. Different actual bytes get distinct raw
fallback files; they are never dropped, regenerated from expected RNG or
sampled. Metadata fields.tsv records every typed field and whether actual
bytes were written or fully compared. The five production buffers and all
calls are unaffected by this outside-timing observer. Identical Make/CMake
observations share only AFTER another full actual-byte comparison.

Budget preflight recorded BEFORE expansion:<=2GB COMPLETE private artifacts,
expected1.08GB data plus<50MB builds; even all5distinct fields/type1.8GB fits.
Recorder reserves1.95GB data maximum; wrapper checks complete artifact total
against2GB and preserves any failure, no artifact deletion. No repeat-
intermediate snapshots: final output per family is the source contract.

`check --capture DIR LABEL 10000000` reads ALL actual a/b/o/o2/o3 fields in
BOTH precisions, independently checks full RNG, source CPU and determinant/
geometry, and calls production ZERO times. It needs actual captures, never
regenerates missing input/output. Full original Make and CMake builds each
run once sequentially because both contracts were requested, not a duplicate
live run. Each has its own once guard/actual exits/label; full captured arrays
are independently revalidated with host/CMake/SAN-built checkers. Original
source/build/kernel/byte-output hashes, real exit receipts, budget and
checkpoints are in `.porting-state/porting_logs/cross-serial`. Root reviews
and commits source only; do not repeat the full native for review.
