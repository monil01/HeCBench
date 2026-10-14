# miniWeather one-rank CPU reference

Plain sequential FP64 translation of `../miniWeather-omp/main.cpp`, checked
against `../miniWeather-cuda/main.cu`, `kernels.h`, and `check_output.h`.
Original attribution to Matt Norman / Oak Ridge National Laboratory remains
in main.cpp. No MPI header, runtime, compatibility API, or domain decomposition
is required. A one-rank exchange is a cyclic local copy, and its all-reduction
is the ordinary local sum. No random calls are active in the original code.

`make && make run` executes the ORIGINAL 400 by 200 thermal simulation through
model time 600, with no warmup or skipped timesteps. Defaults are in main.cpp
so standalone CMake uses the same workload. Compile-time NX, NZ, SIM_TIME and
DATA_SPEC overrides are supported for fixtures, not used to shorten standards.
The original accepts no workload arguments; extra arguments are rejected.

All six original initial conditions, three-point Gauss-Legendre initialization,
four-point interpolation/third derivative hyperviscosity, alternating X/Z
splitting, three RK substeps per direction, gravity, periodic X halos, rigid Z
halos, mountain bottom momentum, and injection inlet are retained. In particular,
hyperviscosity uses the full global dt, including the shortened final timestep,
not a substep dt. Cell-background initialization repeats the centre coordinate
over three weights exactly as the source does; it is not reinterpreted as a
different quadrature. Source kinetic energy is rho*(u*u+w*w), without 1/2.

The timed region is only the original complete timestep loop. Source checks
remain |relative mass change| <= 1e-9, relative energy change < 0 and magnitude
<= 4.5e-5, with NaN rejection. These checks are specific to the thermal standard;
zero-time or other data specifications need not pass that native criterion.
The serial executable additionally rejects nonfinite final fields and returns
nonzero on FAIL, malformed configuration, allocation failure or diagnostic I/O
failure. No clipping, precision substitution, or widened native tolerance.

Optional diagnostics, outside the timed region:

* MINIWEATHER_INPUT_DUMP / MINIWEATHER_OUTPUT_DUMP: raw native-endian FP64 state,
  variable-major [4][NZ+4][NX+4], including source halo values.
* MINIWEATHER_RUN_REPORT: precise time/step count, original mass/energy totals
  and relative changes. No extra stdout is emitted for these diagnostics.

`make check` runs independent analytic hydrostatic, mass/energy, cubic-cell-
average reconstruction, exact constant-rest and boundary/flux-divergence
fixtures over all six data specs and the full standard grid. Fixture analytic
error bounds (1e-12 for rest/divergence/totals; 1e-14 density) are separate from
the unchanged native criterion; per-interface FP64 math checks are exact.
The optional MINIWEATHER_SOURCE_REFERENCE include adds comparisons against a
separately mechanically specialized original OMP source, retaining original
pack/cross-copy/unpack phases. It is not an independent mathematical oracle;
the analytic and independently indexed flux/divergence tests are separate.
Full native output is compared field-for-field against that original CPU source.
GPU execution is unavailable; source audit is not a measured GPU-match claim.
