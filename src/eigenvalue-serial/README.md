# Serial eigenvalue reference

`make run` preserves the original `./main 2048 10000` standard. Build needs only
g++ and the standard library; `main.cpp` includes `utils.cpp` and `kernels.cpp`,
so only main.cpp and reference.cpp are separately linked (parent build fix kept).
CMake Release is also supported. Positive length is normalized using the original
integer round-up helper and minimum 256; positive repeats are executed literally.
Malformed, nonpositive and source-allocation-overflow arguments exit 1.

The complete OMP/CUDA algorithm is retained: libc srand/rand seeds 123 and 133,
original double RNG scaling followed by float conversion, float Gershgorin
bounds, strict-negative float Sturm counts for both endpoints of every interval,
count-prefix redistribution, singleton bisection or equal multi-root splitting,
two-buffer swap, completion test, and native CPU reference comparison. No generic
eigensolver, cache, templates, authored SIMD, threads or offload replaces stages.

Important source workload quirk: host interval buffers persist across warm-ups
and repeated calls. Do not reinitialize them or bypass any source kernel call.
For the actual 2048 matrix, the first convergence takes 11 phases; buffer zero
remains pending, so subsequent calls each execute a complete count/redistribution
phase. Two warm-ups plus all 10000 timed calls are retained. Even already-narrow
singletons still perform the source Sturm evaluations before the width test.
Timing is the original steady-clock timed loop and output label, in microseconds
per repeat; input generation, warm-ups and native verification are not timed.
Serial full standards may exceed the GPU-oriented metadata's 300-second timeout.

All production Sturm/interval operations remain float, interval tolerance 0.001f,
and native relative-L2 comparison threshold 1e-6f. Native comparison deliberately
skips endpoint zero, as the source does. Native PASS/FAIL output and the original
return-zero-on-numerical-FAIL behavior are retained; CLI errors return nonzero.

Precision limitations are not hidden or repaired by widening precision: at the
standard matrix all 2048 midpoint eigenvalues match an independent mathematical
oracle with relative L2 error 7.29063e-7 and maximum absolute error 0.000557704.
However eight exact eigenvalues lie slightly outside returned float intervals
(maximum distance 0.000267787); these intervals are NOT rigorous enclosures.
Arbitrary zero-pivot/zero-coupling matrices can produce NaN in the original Sturm
recurrence and incorrect counts. Such custom matrices are not a CLI input mode.
The original integer helper also retains its sizeof(int)-based shift sequence.

Full source-phase equality, known analytic cases, independent oracle, native,
CMake and sanitizer evidence is in matching private porting logs. Higher precision
exists ONLY in the independent test oracle, never in production. Original source
comparison executes on CPU; GPU unavailable, so no GPU numerical match is claimed.
