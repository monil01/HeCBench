# Serial tensor flip

`make run` restores ORIGINAL `./main 3 1024 100`:1073741824 elements for BOTH
FP32 and FP64. Each has one physical warmup, one complete original CPU-reference
comparison, and100timed physical kernel calls. The old serial3x16/two-call
shortcut is removed. No RNG or dataset is used: input[i]=(scalar_t)i exactly as
in the source. FP32 values above2^24 intentionally have rounding plateaus.

The full existing templated coordinate/division/stride/flip-dimension kernel
body is retained token-identically to OpenMP after removing its pragma. No
global-reverse production shortcut, cached output, combined repetitions, new
template framework, SIMD intrinsics, threading or offload is introduced.
Float/double are explicit instantiations of the ORIGINAL template in a separate
translation unit/no LTO, preserving all202physical production calls. The
original CPU reference body is retained locally. Upstream PyTorch/Caffe2 license
is retained in LICENSE. Standalone host CMake replaces unsupported MODELserial.

The source driver hardcodes three strides and initializes with an int counter;
it therefore supports3dimensions and positive side<=1290, with n<=INT_MAX.
Invalid geometry/CLI/allocation/I/O errors now return nonzero; native FAIL also
propagates failure. Valid input, source integer-to-FP casts, property lines,
PASS/FAIL and timing scopes are retained. Source EXAMPLE mode (2x2x2, first
two axes) is separately tested, not used as the default workload.

`make check` covers1440geometries and239940checks: all axis subsets, duplicate
axes canceling by parity, source-ignored outside axes, rectangular/unit axes,
padded and transposed source views, full byte agreement with the literal CPU
reference, independently nested coordinate enumeration, bijections, input
immutability, canaries and involution.69659integer-cast cases exercise FP32
ties/plateaus through the full native index range, using independently derived
IEEE754 bits rather than a second source cast. Comparisons are exact bits;
there is no tolerance or precision change.

Optional `FLIP_STATE_DIR` captures ONLY full initial input and final timed
output for each type (24GiB total) outside timed intervals. The native warmup
still compares ALL its bytes with the actual CPU reference; warmup buffers are
not separately captured. `./accuracy --check-dir DIR SIDE REPEAT FLIP_COUNT`
validates exact schema/lengths and EVERY captured input/final field against
independent mixed-radix permutation and software nearest-even integer-to-IEEE
bit construction. Default all-axis reversal is an independent mathematical
identity used ONLY in this checker, never as production work replacement.

ASAN/UBSAN/leaks, standalone CMake/CTest and bounded native3/source-state checks
cover both types, views, tails, EXAMPLE, CLI and I/O faults. They are NOT a claim
of a full1024^3x100sanitizer run. Peak normal memory is12GiB for FP32 and24GiB
for FP64 (input/output/reference); stages run sequentially. No GPU execution
or measured GPU parity/performance claim is made.
