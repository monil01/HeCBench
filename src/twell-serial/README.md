Plain serial CPU TwELL gated MLP
================================

`make` builds with g++ only. `make run` preserves the CUDA Makefile's exact
`./main --reps 100` invocation, with hidden=2048, intermediate=8192,
batch=2, seq=2048, layers=16, warmup=10. Invoking `./main` directly preserves
the original 50 timed repetitions. All original flags are supported.

The counter hash, seeds, scales, offsets and round-to-nearest-even BF16 storage
match main.cu. Validation uses seeds 0x11/0x22/0x33/0x44. Inference uses
0x1000+l/0x2000+l/0x3000+l/0xABCD. The weight bias is applied during weight
initialization, not after the gate projection.

Every layer computes the full gate projection, ReLU and packed BF16 gate,
active-feature UP projection, gate multiplication, DOWN projection, and BF16
output. The default path rounds UP products, UP result, gate*UP and DOWN
products to BF16 as in CUDA. High precision uses FP32 UP/DOWN fused multiply-add
and preserves the 32 logical lane partials and butterfly summation order.
These are scalar array loops, not CPU threads or SIMD intrinsics.

Validation is an independent dense computation of both complete gate and UP
projections, fusion, and the full DOWN projection, following reference.cuh.
It preserves the source criterion: no tile overflow and mean absolute error
divided by mean absolute reference output strictly below 0.03. Nonfinite
results also fail. `make check` compares the sparse implementation with a
separate double arithmetic dense oracle, using independent mathematical BF16
rounding and the stricter 1e-3*max(1,abs(expected)) elementwise tolerance.
Fixtures cover zero, one, multiple and maximum-budget gates, both precisions,
both supported feature dimensions, conversion ties, and overflow detection.

The per-repetition input/output pointers restart at the first activation buffer,
exactly as in CUDA; an even-layer stack overwrites that buffer across repetitions.
Setup and validation are outside timing. Only the warmup-free stack repetition
loop is timed. Output labels and performance calculations are preserved, with
the device label changed to serial CPU.

`./main --smoke --layers 3 --reps 2 --warmup 1` explicitly selects a separate
small test (2 tokens, 2048 hidden, 512 features). It does not replace the standard
workload. Add `--high-precision` for the FP32 path. Normal mode retains the
original supported shape constraints.

Portability limits: CUDA atomic packing order is unspecified. This port uses
ascending feature indices, so summation order may differ. CUDA's 31-slot budget
overflow can read/write outside its tile; this port uses the bounded modulo-31
lossy packing and clamped consumption specified in twell-sycl/twell.hpp.
Validation still prints FAIL on overflow. Consequently no CUDA equivalence is
claimed for overflowing layers. Invalid input and failed validation return a
nonzero status, correcting main.cu's unconditional success exit on validation
failure. No tolerance is increased.

Within each call, byte-identical adjacent activation rows reuse the preceding
row's packed gates and projection outputs. Each representative executes the
unchanged arithmetic order and rounding; all outputs are written. This does
not cache across calls, layers or repetitions, and is disabled for in-place
aliases. A 2140100-element bitwise comparison against the original loops,
including nonfinite and changed-weight cases, passed with ordinary and native
compiler flags. The independent mathematical checks also passed.

The full original standard workload completed: all 16 layers, 10 warmups and
100 timed stack repetitions. Validation passed with mean relative error
0.3308%; measured mean stack time was 278.7221 ms. Throughput in TFLOP/s is
nominal dense-equivalent, not actual arithmetic work after row reuse.
See .porting-state/porting_logs/twell-serial for detailed evidence. GPU comparison
is unavailable on the current host (no nvcc, nvidia-smi, or OMP sibling).
No external datasets are required: the source specifies deterministic hash fill.
