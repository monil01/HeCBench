# Serial background subtraction

`make run` preserves BOTH original workloads:4096x2048 pixels, merged0 then1,
102 generated frames each. The first2 iterations initialize the frame ring;
the remaining100 run either three explicit pixel kernels or the fused kernel.
Every generated image and the initial background uses the original
mt19937(123)/uniform-int0..255 stream. There is no input dataset or smaller
default, no repetition cap, SIMD/offload/threading or cached update.

The source rotates pointers AFTER filling the next buffer. Thus the kernel's
`Img` is the frame from TWO iterations earlier, compared with the latest and
previous frames. This unusual delayed-frame contract is retained, not silently
changed to a current-frame filter. A pixel is stationary only if BOTH absolute
differences are at most its OLD threshold (equality is stationary). Its NEW
background byte is then used in the threshold expression. Production retains
binary64 literals0.92/0.08/0.24, binary32 threshold temporary/fmax20, and byte
truncations. In particular, threshold uses the signed difference, not abs.

The standalone host CMake target replaces an accidentally copied MODELomp
registration. Kernel bodies are in a separate translation unit to retain all
physical calls inside the original timing loop. Source timing and native
Max-error/PASS/FAIL stdout are retained; FAIL now returns nonzero. Strict CLI
and allocation/I/O guards reject invalid input. Native valid arithmetic is
unchanged. The original threshold cast is undefined when its truncated value
does not fit a byte, and the ORIGINAL DEFAULT reaches this on its fourth update.
The port explicitly truncates into a representable unsigned integer, then uses
defined modulo256 byte storage, matching the observed original host conversion.
It does NOT clamp to255, increase precision or redesign the threshold formula.
Full captured states are also compared with a separately compiled pristine
original host source to verify this policy on the actual workload. No agreement
with undefined behavior on arbitrary accelerators is claimed.

`make check` validates1048576 controlled pixel states, all byte background/image
pairs at8 thresholds, motion/equality boundaries, split/fused/source-reference
agreement and one million independently generated MT/uniform byte draws.
Independent mathematics uses exact signed128-bit integer dyadic constants and
software nearest-even rounding to53bits then24bits, followed by byte truncation.
This is a genuinely separate arithmetic implementation of the QUANTIZED source
filter, not an assertion that it equals an unquantized real-valued estimator.
The128-bit extension is used only by the correctness checker; production is
plain scalar C++17. The12721 out-of-byte source-domain fixtures are counted
separately and the explicit low-byte policy is tested (including background20,
threshold291->35). They are not silently clamped or treated as portable original
C++ behavior.

Optional `BACKGROUND_SUBTRACT_STATE_DIR` writes `merged-0.bin`/`merged-1.bin`
outside timed intervals. These contain initial background/threshold, then EVERY
actual post-update frame, three input images, background/threshold, original
CPU-reference background/threshold and the split path's moving mask. No reads
of the fused path's unused/uninitialized mask or early frame storage are made.
`./accuracy --check FILE` independently reconstructs ALL original RNG draws,
the delayed frame sequence and every quantized update, while also comparing
each actual native field against the literal original CPU reference. Full
default captures occupy about12.62GB. Captures are opt-in, not benchmark inputs.

ASAN/UBSAN/float-cast-overflow fixtures and bounded native/CMake/source replay
cover both paths, tails and1/2-frame no-kernel cases. These are NOT a claim of
a full102-frame sanitizer run. No GPU runtime or measured GPU parity is claimed;
the original CUDA/OMP files are read-only semantic references. Exact integer
output comparisons use no tolerance relaxation or production precision change.
