# Serial source Backprop

Build with `make`; original standard is `make run` => `./main 65536`.
This executes the original65536-input/16-hidden/1-output FP32 network for ONE
training iteration, seed7, ETA0.3f and MOMENTUM0.3f. No data files/DVC or library
neural network/GEMM are involved. `DUMP=yes` retains original optional OUTPUT;
default does not force the converter's extra million-line dump. Timing keeps
the metadata-compatible `Device offloading time = ... (s)` shape (without a
space before `(s)`) and measures actual host training/data-handling work.

## Source pipeline, including its quirks

Every one of4096 original teams executes all256 logical16x16 lanes. Input and
weight publication, products, five shared-tree phases, every mutated forward
weight store and all partial outputs complete before consumption. The source
tree starts at stride1, adding each product to itself; this DOUBLES the
feedforward dot product. It is intentionally NOT corrected to a conventional
neural net or replaced with a dense library. Per-block partials accumulate in
source FP32 block order, bias follows, then source sigmoid/output/hidden deltas,
absolute-delta error sums, hidden weight/momentum adjustment, restored input
weights, input weight/momentum update and unique block0 bias update all run.

`backprop.cpp` retains original CPU feedforward/training arithmetic, including
literal double promotions and sigmoid overloads. Existing source weight and
input initialization consumes every rand draw, including unused column0 and
bias entries. Targets are0.1, NOT random. Input weights then hidden weights,
then inputs are generated in original order. Standard consumes1179699 draws.
Contraction is off for deterministic written-host source-body comparisons,
not an assertion about CUDA fused-operation bits. Production precision is not
promoted to satisfy a mathematical oracle.

CUDA is authoritative for host/device-value separation: forward-mutated weights
must be restored from initial host weights; fresh computed hidden deltas and
initial momentum are supplied to adjustment. The OMP source maps stale/unset
hidden deltas before the host computation and does not update that map.
Explicit separate scalar arrays implement CUDA's correct transfer ordering.
All training/reduction/update stages and source work execute. Snapshot writes
are outside timing; observable device momentum storage lives until its snapshot,
so host deallocation bookkeeping is not claimed identical to GPU timing.

The original native reference is retained locally, not used as production.
It recomputes outputs/deltas on already-updated hidden weights and adjusts bias
once PER BLOCK, while actual CUDA production adjusts bias only for block0.
It also mutates net hidden state a second time. Original flattened updated
input weights are not copied into `net->input_weights`. These behaviors are
preserved and independently checked, not silently replaced by a generic trainer.
Positive standard weights saturate hidden activations; native PASS alone would
therefore miss many defects. Every actual phase array is validated separately.

## Independent accuracy and honest gradient limitations

`make check` validates all source states on the actual65536 shape plus small,
nonsaturated and nonzero-momentum fixtures. `source_cpu.h` uses separately
named original CPU helper bodies and original source reference tree, plus a
literal CUDA adjustment lowering with the correct unique device bias. It
never calls production to generate expected values. All weights, activations,
deltas, momenta, partials and error scalars compare bitwise and finite.

Independent long-double direct affine/sigmoid/chain-rule mathematics checks
every actual partial, activation, delta, error sum and weight/momentum formula
with the unchanged strict native absolute `<1e-3` gate. Independent glibc2.39
TYPE3 additive/Park-Miller RNG modeling authenticates actual initialization
without calling production rand/srand/generator/loader. No cross-libc RNG-match
claim is made. Known basis/subtree tests verify every stored tree row, first-
stride doubling, block/lane boundaries and momentum. Scalar loss finite
differences verify original CPU multi-output training and device output weights.

IMPORTANT: because the device forward sum is doubled but its input update
omits that derivative factor2, the source nonbias input update is HALF the
true gradient of its own forward network. Finite differences explicitly check
and report this source inconsistency; production is not altered to hide it.
Bias derivatives are not doubled. A large-cancellation FP32 probe likewise
reports source0 versus exact-real2; it is a known rounding diagnostic, not
passed via FP64 production or a widened tolerance. Normal source inputs and
all actual native fields pass independent mathematics at original tolerance.

For full native capture, set `BP_STATE_PATH` to an owned private path before
`make run`. Three records retain initialization, actual production, and actual
post-reference state, including flattened device weights/momentum/partials.
`./check_state <actual.state> --standard` enforces65536/16/1 and checks every
actual scalar with independent RNG, separate source CPU and mathematical replay.
It never uses snapshots as production input or cached results.

## Safety and scope

Unused/uninitialized scalar scratch slots are zero-defined without RNG draws.
Invalid/zero/overflow/non-multiple16 CLI input fails; source16/1 kernel shape
is unchanged. Native checks reject nonfinite weights and return real failure
through training/setup/main instead of unconditional exit0. Original strict
`fabsf(diff)>=1e-3f` rejection remains. A private NaN driver verifies FAIL/exit1.

CMake, unsuppressed ASan/UBSan, CLI and native snapshot checks are recorded in
private logs. Legacy save/read serialization functions are unreachable from
this benchmark, retained unchanged and NOT claimed safe/tested (their original
fwrite/count/header issues remain). GPU unavailable: read-only source audit and
CPU adaptation only, never a measured GPU match. No threads, authored SIMD,
offload, new templates, result cache or workload reduction is introduced.
