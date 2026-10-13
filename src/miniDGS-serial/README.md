miniDGS serial reference

Derived from Tim Warburton's MIDG sources in ../miniDGS-cuda (LGPL; see LICENSE).
Build with `make`, run the original standard workload with `make run`, and run
the independent mathematical checks with `make check`. No MPI, GPU runtime,
OpenMP, threads, or SIMD intrinsics are required.

The original 309-vertex, 1022-tetrahedron mesh and order-six operator data are
included verbatim. N=6 means 84 volume nodes and 28 nodes on each of four faces.
Only order six has checked-in operators, as in the original repository.
The Makefile retains N=6 and NP=2; NP documents the original MPI invocation and
does not partition the serial calculation. Every element is computed once, in
input order. MPI load balancing and message exchange become local face pairing
and direct neighbor reads; partition-dependent stdout order becomes mesh order.

Initialization is zero H/Ex/Ey and Ez=cos(pi*x)*cos(pi*y)*cos(pi*z), without a
random seed. Geometry and initialization use double; operators, fields,
residuals and lifting use float. The volume loop follows the original shipped
CPU RHS, algebraically equivalent to CUDA's reference-coordinate derivatives
then coordinate transformation. Surface jumps are evaluated in float and
promoted to double for dot products/fluxes, matching the CUDA surface kernel.
Boundary conditions retain the original electric reflection sign.

All volume, numerical flux, lift and low-storage Runge–Kutta stages are present.
The printed mesh-based dt is retained, including the original solver override
to 0.001 and clipping to FinalTime=0.00050: one timestep, five RK stages.
Timing excludes initialization and output. Check-mode timing includes oracle
work and must not be used as a performance measurement. Standard stdout retains
Hello messages, the serial rank diagnostic, dt, timing/GFLOPS, every Ez sample
and final Ez range. There is no added PASS line in the standard workload.

`--check` additionally checks analytic degree-six monomial derivatives,
coordinate gradients, outward normals and reciprocal face maps. A separate
long-double solver uses component gradients and vector cross products; it
carries its own field/residual state through all five stages. All six RHS,
residual and field components are checked at every stage with the unchanged
bound abs(actual-expected)<=1e-3*max(1,abs(expected)). It never calls the
production RHS. PASS evidence is written to stderr.

tests/smoke.neu is a distinct smoke fixture: original elements 1 and 6 sharing
a face, with original vertex coordinates. It is never used by `make run`.
CUDA runtime comparison requires a CUDA toolchain/device and MPI/ParMetis;
there is no miniDGS OpenMP implementation in this repository.
