# Laplace3D, plain host serial

`make && make run` executes BOTH original Make commands, unchanged:

```
./main 128 128 128 100 1
./main 512 512 512 100 0
```

Standalone CMake: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`,
`cmake --build build`, then run those same arguments with `build/main`.
`make accuracy && ./accuracy` runs bounded source/math fixtures. No MPI,
OpenMP, GPU runtime, authored SIMD, concurrency, new templates or external data.

## Source contract

Provenance: `../laplace3d-omp/{main.cpp,kernel.h,Makefile}` and
`../laplace3d-cuda/{main.cu,kernel.h,reference.h,Makefile}`; repository overview
credits gpgpu-sim/ispass2009-benchmarks. No external replacement algorithm.
The existing serial scalar stencil already covered every grid point. Its body
is retained verbatim in `kernel.cpp`, the OMP body without the target pragma.
Separate translation units and no LTO retain every physical call.

Storage is x-contiguous FP32. Sum order is x-, x+, y-, y+, z-, z+,
left-associated, then multiply by 1.0f and divide by 6.0f. Six Dirichlet faces
are copied, not periodic/reflected/clamped. All interiors start zero; faces
start one. There is no RNG, stopping criterion or analytic production shortcut.
One physical warmup writes the destination WITHOUT swapping; the first timed
update repeats that same input. Exactly REPEAT calls then swap both pointers.
Both Make workloads perform 100 timed calls plus that warmup. These are finite
Jacobi steps, NOT a demonstrated steady-state PDE solution.

CUDA uses 32x8 logical lanes and shared three-plane sliding storage, with halo
loads then a barrier, computation then a barrier for every z plane. Its actual
six-neighbor reads/boundaries match the OMP mathematical stencil. CUDA and
`reference.h` multiply a rounded FP32 sixth instead of the OMP division. That
source difference is preserved: native reference still uses its original
rounded sixth and unchanged absolute 1e-3 threshold. Exact-source tests use
OMP arithmetic; independent tests use long-double mathematical averaging.
No GPU execution is available: source audit only, NEVER a GPU-match claim.
CUDA's first sliding shift reads uninitialized shared slots whose values are
not consumed by interior computations at the first boundary plane; the plain
OMP scalar implementation does not reproduce those incidental reads.

## Safety and evidence

The OMP host verification arrays are uninitialized in the original driver.
The previously repaired serial initialization/reset from the genuine initial
field is retained, consistent with CUDA's host-reference initialization.
Verification FAIL now exits 2; invalid CLI/allocation/evidence errors exit 1.
Strict integer/positive dimension, NX-multiple-of-32, verification-flag and
original signed-int indexing overflow guards precede allocation. Explicit
nonfinite checks reject NaN rather than letting an ordered comparison pass.
The RMS display now uses `sqrt(sum_squared_error / grid_size)` rather than
the original mis-parenthesized diagnostic; the FP32 native tolerance and
arithmetic are not changed. Verification-disabled runs still check finiteness.

Optional `LAPLACE3D_CAPTURE=/owned/prefix` writes complete warmup/final/previous
arrays to `prefix.NXxNYxNZ.bin` (exclusive create, no overwrite). Optional
`LAPLACE3D_COMPARE` streams full byte comparison against existing evidence
while executing the actual workload. Mutually exclusive. Header: six native
uint32 values (magic 0x4c503344, NX, NY, NZ, REPEAT, field_count=3), followed
by three native FP32 arrays. All I/O occurs before/after the original timed
loop, no I/O between timed iterations. It can affect cache state, so these
timings are host evidence, not directly GPU-comparable performance claims.
No intermediate timed states are separately recorded; both final ping-pong
buffers and the entire actual warmup are captured losslessly. BOTH standard
captures total 1,635,778,608 bytes; CMake compares those files, not duplicates.

`./accuracy /owned/prefix.NXxNYxNZ.bin` reads EVERY captured value, replays
all physical FP32 OMP-source steps with independent input initialization and
bit-compares all three complete states. Separately it evolves the entire
initial field for all steps using long-double nearest-neighbor mathematical
averaging with different grouping/axis order, and checks all three actual
fields at unchanged absolute 1e-3, finiteness and [0,1] maximum bounds. No
production kernel call is used by either full-capture oracle. Oracle RAM is
two full long-double fields; no additional large disk artifact. Bounded tests
add constant/affine/discrete-harmonic fixed points, a Dirichlet sine product
with exact finite-step eigenvalue, impulse neighbor weights, polynomial
manufactured evolution, deterministic irregular fixtures, thin/tail shapes,
odd/even pointer swaps, reference precision and source boundaries. Test RNG
is fixture-only; the benchmark has none.
