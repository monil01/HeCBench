# XLQC plain serial SP/DP reference

Original XLQC by Xin Li (2015), BSD3; PyQuante integral routines by Richard
P. Muller, modified BSD. LICENSE and int_lib/LICENSE/attributions retained.
Derived from xlqc-omp; complete CUDA/source/helper audit retained privately.

Build with a system GSL installation: `make`, then `make run`. Both ORIGINAL
commands run, `./main sp` AND `./main dp`. If GSL is not installed system-wide,
set `GSL_PREFIX=/your/real/gsl/prefix`, optionally GSL_INCLUDE_DIR and
GSL_LIBRARY_DIR, or GSL_CFLAGS/GSL_LIBS. No stub or system install is supplied.
CMake uses find_package(GSL); set GSL_ROOT_DIR/CMAKE_PREFIX_PATH as needed.
No temporary verification prefix is hardcoded in these build files.
For a non-system shared-library prefix, configure the platform loader too
(for example LD_LIBRARY_PATH including its real GSL/CBLAS library directory).
An executable RUNPATH alone need not locate indirect libgslcblas dependencies.

The authentic example.tar.gz is tracked by the original DVC pointer (MD5
b63a8a847119dbb8daf69de5bc9ad244,1816bytes). Extract into this directory to
obtain example/geom.xyz and example/basis.dat. The standard is H2O/STO-3G,
seven contracted functions/21primitives, not a reduced or manufactured case.
Recovered/generated inputs remain ignored. The original parser writes
basis_element.dat and basis_all.dat under this owned example directory.

Main includes both Rys .cpp fragments: compile them through their parent,
not independently. Owned copies of basis/scf/crys/cints and headers provide
the original actual host pipeline with genuine GSL eigen/BLAS/DIIS routines.
All polynomial coefficients and SP/DP primitive bodies retained. SP keeps
source float storage and its original mixed-literal promotion behavior;
both paths accumulate lane partials and J/K matrices in original double.
Each nprimitive*nprimitive team executes all8x8logical lanes, strided inner
loops, screening1e-16, then original t1/t2 reduction after all shared slots
are ready. The SP J source's || guard computes mirrored teams redundantly:
retain that work with deterministic ascending-team overwrites, not a claim
of uniquely defined parallel writes. No thread/SIMD/offload/index stub/cache.

Original hydro-free quantum pipeline: geometry/nuclear repulsion; S/T/V;
primitive packing; original contracted screening values (not silently changed
to square roots); GWH initial guess; incremental Fock J/K construction;
six-slot DIIS; genuine GSL diagonalization; density/energy; original convergence
ALL three checks |deltaE/E|<1e-9,rmsD<1e-7,maxD<1e-6. No fixed iteration cap,
skipped integrals, reduced repeats, generic replacement solver, precision or
native tolerance change. Historical Mem_on_Device label describes retained
array-footprint arithmetic, not an actual GPU allocation.

P1 safeguards reject unknown CLI flags (valid sp/dp/5d/6d and defaultDP retained),
invalid/nonfinite geometry and quadrature domains; close source file/leak
omissions; free all original arrays; reject nonfinite SCF states. Original
Rys orders6/7 are unimplemented; fail explicitly instead of using uninitialized
roots. Supported S/P/D functions need at most five roots. No invented higher
order coefficients or generic production quadrature is substituted.

Optional XLQC_STATE_DUMP is a filename prefix: appends .sp.state/.dp.state.
Dump is outside ALL original timed stages. It includes dimensions/iteration,
energies,13fullSCF matrices,orbital energies,primitive layout/mapping,last
primitive J/K arrays and actual density/screening inputs. No extra stdout.

`make check` tests independent Gaussian/Laplace quadrature, Boys moments across
all original branch boundaries, s/p/d primitives, full-lane contraction and
screening/invalid-domain cases. `fullcheck native.state raw.bin` independently
checks the genuine full21primitive tensor, known H2O/STO-3G definitions,
S/T/V,closed-shell/eigen/electron-count invariants and a separate mathematical
RHF using analytic Gaussian/Laplace integrals and Jacobi diagonalization.
math_oracle is TEST ONLY and never linked by main; production remains literal
source Rys/GSL/DIIS. Actual SP/DP physical errors are reported. For new tests
with no original integral-accuracy threshold, use the runbook's predefined
1e-3*max(1,|expected|) bound (declared before tests); native SCF thresholds
remain unchanged. Exact source CPU raw integral/fullSCF comparisons are separate.
No measured GPU-match claim: GPU unavailable; read-only source audit only.
