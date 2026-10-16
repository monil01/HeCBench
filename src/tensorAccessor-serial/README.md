# Serial tensor accessor

Derived from the bundled CUDA/PyTorch accessor example; the original
redistribution notice is retained verbatim in LICENSE. Originals are read-only.

Plain host C++17 translation of the CUDA raw and packed contiguous accessors.
`make run` retains `8192 8192 1000`, row-major FP32 inputs, seed123 and the
original `rand()/float(RAND_MAX)` stream. Sizes and strides remain `{rows,cols}`
and `{cols,1}`. Both kernels use the source ascending-column FP32 dot product;
no BLAS, cache, higher precision, authored templates, SIMD or concurrency.

The source performs **both** packed and raw calls per warmup iteration, then
one raw and one packed timed call per repetition: four calls per repetition
in total. The previously omitted second warmup call is restored. Separate
non-LTO kernel definitions and per-family counters retain the complete work.
FP contraction is disabled for the canonical nonfused host CPU arithmetic;
no executed CUDA or GPU bit-match claim is made.

The original absolute1e-3 native comparison remains. Invalid/overflowing
dimensions, allocation failures, nonfinite results and failed verification now
return nonzero instead of silently succeeding. These are safety P1 changes,
not alterations to supported positive input/default contracts.

Optional `TENSOR_ACCESSOR_CAPTURE=new-file` records every matrix/vector input,
CPU reference, final warmup/raw/packed result and physical call counts.
Snapshots are outside timing and exclusive-create/write/close failures propagate.
`make check` tests known signed/constant/zero/cancellation/tail cases and RNG.
`./accuracy --capture file` checks every actual input with independent glibc
and integer IEEE round-even normalization, every phase against the literal
CPU expression, and every row against reverse-column long-double dot products
at unchanged absolute1e-3. Reduced verification is not a full-standard rerun.
