# Serial packed 3-bit matrix-vector benchmark

Both original kernels execute for every column, 256-element tile and call.
The normal path uses FP32 arithmetic; the faster path stores its vector and
paired intermediate fused operations in actual binary16, then combines pairs
into FP32 tile/output sums. Native data are the original deterministic packed
weights, unit vectors, scales -1 and zero offsets. Each call resets output;
both warmup validations and both independent timed repetition loops remain.

Unsigned shifts define the original intended packed word bits; the original
signed initializer's overflowing left shift is not executed. The kernel's
immediate unsigned reinterpretation and bit masks establish this word contract.
CPU half fused operations use binary64 expression evaluation and one binary16
rounding; on this driver's bounded integer operands that result is exact.
GPU atomic addition order and device timing are not reproduced.

Default dimensions remain 49152 by 12288. Rows must cover 1024-element groups
and columns 256-element tiles in dimension-only verification copies; no partial CUDA launch
or arbitrary fractional-input half rounding claim is made by driver checks.
