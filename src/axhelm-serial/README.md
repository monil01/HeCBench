Plain C++17 FP32 serial axhelm, polynomial degree fixed at seven (eight nodes
per axis). Ndim selects one or three independent fields, not polynomial order.

`make run` executes both original contracts: `./main 1 8000 100` and
`./main 3 8000 100`. Each repeat recomputes every element and output. The driver
preserves original drand48 initialization/order, Gauss nodes, differentiation
matrix, geometry layout and scalar CPU reference helper. Timing covers the
repeated kernel calls with a steady clock, excluding setup and verification.
Printed elapsed time retains the source's mean nanoseconds and output shape.

The plain host kernel visits all 64 logical i/j lanes and eight k slices per
element. Plane load and metric-flux phases finish before neighbor contractions;
scalar and three-field paths preserve their different FP32 accumulation orders.
Native maximum-error reporting is retained, with CUDA's strict maxError < 1e-3
PASS/FAIL threshold and a nonzero failure exit. Nonfinite results fail.

Make and standalone CMake link installed sequential Netlib LAPACK/BLAS static
archives and libgfortran, avoiding shared threaded BLAS alternatives. GNU host
compiler only; no GPU/OpenMP/thread runtime, source intrinsics or offload flags.
Make's NETLIB_DIR can specify a different installed sequential library root.
Mesh helper arithmetic is retained; temporary workspaces are now freed.
