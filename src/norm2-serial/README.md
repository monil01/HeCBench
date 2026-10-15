# norm2 serial reference

The primary specification is `norm2-omp/main.cpp`: FP32 input and squares,
FP64 ascending accumulation, host square root rounded to an FP32 output.
All eleven original sizes (524288 through 536870912) and all 100 repetitions
are executed by `make run`. There is no warm-up, formula replacement, cached
norm, explicit SIMD, threading, or accelerator runtime. The separate kernel
translation unit, compiled without LTO or fast-math, keeps every scan opaque
to the caller. Input initialization and source CPU gold are outside timing.
The optional raw-sum observer adds one FP64 store per timed call; output and
input capture/comparison are outside timing. Timings are CPU-only.

The source's native absolute `1e-3f` criterion compares **FP32-rounded gold**
to FP32 output; it does not assert `1e-3` error against the unrounded real
norm. The independent checker proves exact sums and nearest-even FP32
rounding of every original result using integer-squared rational midpoints.
For N=7q+r the exact squared norm is 91q+r(r+1)(2r+1)/6. All squares and
partial sums are exactly representable in the source FP64 accumulator.
The checker separately replays the original square/sum from every actual
captured input word, checks every sum/result bit, and reports unavoidable
real-number rounding error without relaxing the original native criterion.
Fixtures cover zero, signed values, tails, scale/sign invariance and NaNs.
CUDA uses opaque cuBLAS; no claim is made about its internal algorithm or
GPU bitwise parity. Manual cross-model verification uses the complete OMP
CPU semantics and the original PASS/FAIL condition, not GPU execution.

`NORM2_CAPTURE=path` writes actual state and `NORM2_COMPARE=path` compares
every newly computed actual byte against an existing frame. They are mutually
exclusive and never feed input or results into production. The host-endian
format has magic NORM2A01 and three uint32 fields (repeat, first, last),
then for each size: uint32 N, FP64 source gold, N losslessly encoded actual
input words, and repeat pairs of FP64 sum and FP32 result. Each dictionary
byte maps to the corresponding exact FP32 integer 0..6 only after checking
the actual word bit-for-bit (including rejection of negative zero); this is
not a generated substitute for capture. All 1,073,217,536 actual original
input words and all 1100 actual sums/results are retained in ~1.073GB.
`accuracy --standard path` requires the full original header and verifies
every field. The CMake full run makes all 1100 real calls then compares all
bytes; no duplicate large capture is needed. Sanitizer artifact validation
is distinguished from a full 100-repetition sanitizer production run.

Valid nonpositive integer repetitions still clamp to one as in the source.
Malformed/out-of-range integers, allocation failures, nonfinite results,
capture errors and numerical FAIL now return nonzero, rather than silently
reporting partial success. Original success label and size lines remain;
only the misleading omp timing label is renamed serial. `NORM2_FIRST` and
`NORM2_LAST` default to the unmodified original limits; explicit alternative
compile definitions are used only for bounded fault/sanitizer fixtures.
The repository license is copied locally without a new license grant.
