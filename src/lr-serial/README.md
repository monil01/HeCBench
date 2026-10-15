# LR plain CPU serial reference

This is the original temperature LINEAR regression, not logistic regression.
Build: make; standard: make run (EXACT ./main 100000 0).
CMake: cmake -S . -B build && cmake --build build.
No accelerator/compiler/runtime/library dependency or authored SIMD/threads.

Authentic dataset: original lr-sycl/assets.tar.gz.dvc, MD5
75cc2a6282a59b61ccdc60599f4134b9,size340173. Extract authentic archive in THIS
directory to assets/temperature.txt,96453rows (1531groups of63). Owned relative
paths avoid writing nonserial inputs/results. Recovered assets and generated
binaries/objects/results ignored. No fabricated/synthetic standard dataset.

Original OMP/CUDA kernel bodies translated into whole logical teams/lanes.
Every group initializes all63FP32 values then barrier-separated reductions
63->31->15->7->3->1, retaining odd last-lane fold-in and operation order.
Across1531groups the source final FP32 left fold remains unchanged. Preserve
source sufficient statistics x,y,xy,xx, source FP32 expression evaluation BEFORE
assignment of denominator to double, FP32 coefficient storage, powf and R2
ratio converted to int (truncate, not round). No precision/tolerance change.
Original iterative path remains its distinct FP32 left fold; it need not be
bit-identical to the staged path.

Both source timed loops physically run100000kernel calls each; kernel.cpp is a
separate translation unit with no LTO/pure annotation or invariant-result cache.
No reduced repeats/shortened dataset, closed-form production replacement or
generic regressor. Source timing intervals and output labels/equation precision
retained. _results.txt appends parallel/iterative intercept,slope,ktime,R2;
ktime retains source nanosecond units. Native source has no numericPASS/test
tolerance; usage-only execution is NOT validation.

Valid CPU offset0..100 retained: source splits groups rounding host work up.
Native standard is offset0. Original nonzero-offset host rsquaredOMP uses x-mean
instead of y-mean and swaps coefficient roles; retained explicitly as SOURCE
behavior, not silently repaired into another algorithm or claimed correctOLS.
Host branch runs once as original, while offset0 path performs all repeats.
Any physical-quality claim here is for the standard offset0. GPU unavailable:
read-only CUDA audit and separately serialized original CPU source only.

P1 guards reject invalid CLI/repeat/offset, incomplete/malformed/nonfinite data,
unsupported non-whole63group API dimensions and degenerate/nonfinite determinant/
R2/int conversion. Reject undefined answers rather than invent them. Native
valid arithmetic unchanged. Trusted data reader retains atof-equivalent
double-to-float conversion. No new singular-data precision workaround.

Optional LR_STATE_DUMP is filename prefix, stages parallel_sum/parallel_r2/
iterative_sum/iterative_r2/coefficients appended after dot. Each stage has all
group FP32s then totals; coefficient file4FP32. Dumps outside original kernel
timers, not extra statistics computation. No dump is enabled by default.

make check / CTest: test-only independent centered long-double OLS, real moments
and R2, known y=2x+3, odd folding/rounding and authentic full data. A recursive
source dependency DAG provides exact rounding checks, distinct from production
staged arrays; original OMP source is independently serialized privately too.
Independent math bound is runbook abs(error)<=1e-3*max(1,abs(expected)), declared
before tests, not widened; no native threshold exists to change. Integer R2
quantization checked exactly, pre-truncation ratios checked mathematically.
Tests do not become production and synthetic fixtures never replace native.
