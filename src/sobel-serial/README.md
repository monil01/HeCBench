# Serial Sobel

`make run` keeps the original checked-in 128x128 24-bit BMP and 100,000
physical calls. Each call evaluates all126x126interior pixels and allRGBA
channels:1,587,600,000pixel updates /6,350,400,000channel magnitudes. The
original complete OMP pixel body now lives in a separate translation unit,
without LTO; no result cache, filter library, SIMD or threading is authored.
The reference.cpp CPU implementation is byte-identical to the original.
Original vector helpers, FP32 operation order, divide-by-two magnitude,
saturating/truncating byte conversion and zero-initialized untouched border
are unchanged. No warmup is invented and no iteration is dropped.

Make and CMake are standalone host C++17 builds. The original AMD copyright
and conditions are retained; main.cpp's legacy text encoding was normalized
to UTF-8 without changing its notice. Shared/nonserial SDK sources are read
only. Strict arguments, positive iterations, allocation and optional capture
failures now return nonzero. Existing native relative-L2 tolerance1e-6 and
comparison body remain unchanged, including its exclusion of scalar index0
and FAIL when the reference norm is zero. A constant image therefore has
mathematically correct zero gradients but still fails that original native
self-check; independent fixtures check every byte instead of hiding this.

The unchanged SDK BMP reader is not a general robust codec. A preflight
guard accepts its safe well-formed domain: positive dimensions<=16384,
uncompressed8/24-bit BMP,40-byte info header, exact palette/pixel offsets and
file length, width divisible by4(no row padding). Top-down/extended-header/
padded/noncanonical or truncated inputs are rejected before SDK arithmetic
or allocations. These cases are not silently reinterpreted by a new loader.
Storage row order is preserved. Source24-bit BGR bytes becomeRGB with alpha255;
source8-bit palette entries are copied raw to uchar4, a different channel
interpretation deliberately preserved. The original canonical input hash is
`293259b690fbe0026827f29d6f1050c4831b7e85343568211ad708daef8013a6`.

`make check` covers392images with allchannels, small dimensions, borders,
impulses, gradients, saturation, canaries and repeat/input-immutability checks.
The independent oracle uses integer3x3 masks and integer-square-root followed
by divide2/clamp. All2,080,801possible squared-gradient norm integers are
checked against the source FP32 sqrt/truncation path: integer arithmetic and
FP32 spacing prevent an integer threshold crossing in this range. Exact byte
equality is required; no accuracy tolerance is introduced or widened.

`SOBEL_STATE_FILE=/new/owned/file` optionally records every actual input,
production/CPU RGBA byte and both actual float comparison arrays after timing.
Standard capture720,920bytes/327,680fields. `./accuracy --check FILE BMP 100000`
checks ALLfields against independent BMP decoding, the literal CPU reference
and integer-convolution/isqrt math, including border/index0/alpha. No output
sampling or hashes-only accuracy check. Captures are final arrays, not every
overwritten intermediate pass; all source calls still run physically.
No measured GPU/offload parity or CUDA partial-grid equivalence is claimed.
