Plain serial CPU translation of the CUDA structured Fast Iterative Method.

`make run` preserves the original `-s 512` workload. CLI defaults remain
`-s 256 -m 0 -i 10 -o output.nrrd`; `-m 1` selects the original egg-carton
speed map. There is one solve, not an added benchmark repetition loop.

Each outer iteration retains all six source stages: local block Jacobi solve,
convergence reduction, converged-block neighbor insertion, one-step neighbor
check (copying existing active tiles), second reduction, and active-list rebuild.
Both buffers, frozen halos, 4x4x4 block layout, fixed origin seed, source list
ordering and even the original y-neighbor wrap rules are preserved. Every voxel
has the source's true mask. The constant speed map is stored implicitly as 1.
The default solution uses double precision and the source's `sqrtf` expressions;
`EXTRA_CFLAGS=-DFLOAT` retains its optional float solution/EPS variant.

Timing encloses the complete six-stage solve and excludes map/seed setup and
NRRD output. Original result and timing labels and raw double NRRD order remain.
No GPU toolchain, threading, OpenMP or SIMD intrinsics are required.

For nonmultiples of four, the upstream speed copy accesses out of bounds. This
port generates the padded map safely and crops the NRRD to the requested shape.
Zero iterations/dimensions and volume sizes exceeding the original 32-bit
volume range are rejected instead of permitting undefined behavior. These
changes do not affect either original standard or default dimensions.

Validation evidence and independent oracle programs are in
`.porting-state/porting_logs/eikonal-serial/` (repository root). The full 512-cubed
run, 37,783 independent marching/bisection voxel checks, 10,000 local residual
checks, ASan/UBSan smokes, Make/CMake builds and stored CUDA artifact comparison
passed. Comparison uses `1e-3 * max(1, abs(expected))`; solver EPS is unchanged.
A fresh CUDA run is unavailable on the current host.
