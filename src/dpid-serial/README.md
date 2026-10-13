Serial dpid reference

`make run` preserves `./main 640 480 0.5 100` and the original generated
8192 by 8192 RGB input. No data files are required. Input bytes use the exact
64-bit LCG constants and seed 123, with one x/y/z draw per pixel.

CLI: output width, output height, lambda, repetitions. One zero output
dimension is inferred from the original aspect-ratio/round rule; two zeros
are rejected. Negative sizes, nonpositive repeat and nonfinite lambda are
rejected safely. Finite negative lambda is accepted unless its weighted
normalization becomes singular/nonfinite, in which case execution fails.

Both source kernel stages run for every repetition: fractional patch guidance,
byte quantization, 3x3 binomial guide filtering, normalized RGB L2 distance,
lambda reweighting, fractional area weighting, and normalized/truncated RGB
output with the source zero-weight fallback. All scalar calculations remain
float. Ordinary 32-entry arrays reproduce each lane's linear pixel traversal
and reduction tree 16,8,4,2,1; there are no GPU calls, intrinsics or threads.
The host build disables contraction and uses standard sqrt/pow rather than
CUDA fast-math approximations.

Independent verification integrates geometric pixel/patch intersection areas
in double using nested rows/columns, separately constructs the guide filter,
then performs distance reweighting. It shares no production accumulation,
contribution, filtering or reduction functions. Integer byte comparisons use
the source's maximum-channel-difference <=1 rounding allowance. Exact
matches print Verification PASS; tolerated drift retains the source-style
numeric diagnostic and rounding message, without claiming exact equality.
Differences beyond one byte return failure. The full image is actually
processed and every output pixel is checked; the verifier is untimed.

`make run-smoke` separately builds main-smoke with DPID_SMOKE_ONLY, using a
64 by 48 input and arguments 13 9 0.5 3. The standard main never inherits
the smoke input size. `make check` tests random, constant, zero and checker
images, one-pixel/odd/border/upsampling/identity shapes, lambdas 0/.5/1/2,
analytic properties and an independent shift-and-add LCG oracle.

Timing uses a real steady clock around both stages and all repetitions,
excluding generation, allocation and verification. The original generic
Average kernel execution time label is retained. Kernel computation lives
in a separate translation unit with no default LTO. See private manifest
and checkpoint for actual standard/CUDA results; smoke is not proof of
standard workload completion. Copyright and BSD terms retained in LICENSE.
