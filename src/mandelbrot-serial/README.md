# Mandelbrot sequential source reference

Owned, standalone C++ helpers derived from the Intel MIT-licensed OMP/CUDA
sources. Original copyright/SPDX notices retained; see [LICENSE](LICENSE).
No nonserial sibling includes, authored SIMD, threads, offload, or new
template framework. The historical `MandelParallel` name and timing labels
are retained for source/metadata compatibility: execution is sequential.

`make run` executes original `./main 1000`, also the metadata contract. The
fixed grid is **1080 rows by 1920 columns**, with FP32 coordinates:

```text
real(i) = -1.5f + i * (2.0f / 1080)
imag(j) = -1.0f + j * (2.0f / 1920)
```

Upper endpoints are exclusive, and the reciprocal/multiply/add operations
are source FP32. No RNG, dataset, resampling, pixel interpolation or row/grid
coordinate cache is introduced. The old 360x640/5-repeat serial workload is
not the source standard and is no longer used.

For every point, start `z=0`, test `real(z)^2+imag(z)^2 >= 4.0f` **before**
the update, then compute source FP32 `real=r*r-im*im+c.real` and
`imag=2*r*im+c.imag`, incrementing the count. Cap is exactly100; no check after
the final update. Thus c=2 and c=-2 return1, c=1 returns2, and c=0,-1,+i,-i
return100. This differs from conventions using a strict `>4` escape test.

There is one physical untimed warmup plus **1000 physical timed full-image
production calls**, followed by one physical full source-CPU evaluation.
Every call overwrites every pixel. No stored image is reused as computation,
no repetition is collapsed, no cardioid/periodicity optimization is added.
Production is a separate translation unit with the literal serialized OMP
loop; source CPU evaluation retains its distinct original loop and FP32 Point
logic. A default no-op post-evaluation observer is outside kernel timing;
private source auditing replaces only that observer. Its instrumented times
include validation overhead and are not production performance evidence.

Native verification counts unequal integer iteration counts and rejects a
fraction **greater than0.05**, with exact shape matching. This original5%
rule is unchanged. Separate complete-image bit comparisons provide stricter
deterministic host-source evidence; they do not widen native tolerance.
The source prints `Success` on completion, NOT a fabricated PASS label.
Errors print `Failure` and return nonzero; invalid/incomplete/overflowing or
nonpositive repeat arguments are rejected without the original abort.

## Numerical accuracy and limitations

Full source comparisons and independent math are required, not merely two
calls to the same production routine. Validation separately executes original
OMP Point/Scale code on independent buffers at every production call, including
warmup. All1001 full images are compared online without large per-call dumps.
An independent per-operation FP32 interpreter checks every count and grid
coordinate. A different `complex<long double>` recurrence and outward-rounded
long-double intervals assess the real mathematical orbit at those actual
FP32 coordinates; known-point, conjugation, rectangular/boundary and native
5%-threshold fixtures supplement whole-field checks.

Chaotic boundary points can yield different escape counts in FP32 versus
higher precision. FP32 grid rounding can also make nominal opposite grid
coordinates nonexact conjugates. Higher-precision count discrepancies and
interval-ambiguous orbits are reported, not silently repaired or forced into
the native5% source-comparison rule. A capped count100 does not prove true
infinite-time Mandelbrot membership. No precision/tolerance/coefficient or
iteration-cap change is made to improve apparent agreement.

GPU unavailable: original CUDA indexing/bounds and recurrence receive a
read-only source audit only; no GPU runtime match is claimed. Accelerator
FMA/contraction/fastmath can shift chaotic boundary counts; preserving source
FP32 expressions does not promise cross-device bitwise equality.

Optional `MANDELBROT_STATE_FILE`, after native checks, captures both complete
int32 count fields and separable FP32 row/column coordinate fields. An absent
file is created exclusively; an existing file is compared fully read-only,
never fed to production. Original shape capture16600864bytes. Source audit
uses online full-image comparisons instead of per-repeat files. Private
receipts/checkers/manifest record actual fullnative/CMake/SAN/source/math exits;
no incomplete gate should be inferred as passed from this description.
