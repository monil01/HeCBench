Plain serial CPU HPL
===================

This product includes software developed at the University of Tennessee,
Knoxville, Innovative Computing Laboratory. The numerical specification is
the checked-in HPL 2.3 under `../hpl-cuda/src/hpl-2.3`; see LICENSE.md.

`make run` reads the exact original `HPL_small_gpu.dat` deck, retained as
HPL.dat. It requests **two** N=24576, NB=2048 solves, not the unused third
size or unused extra blocking values printed on the deck's value lines.
No automatic size reduction or iteration cap is present. Initialization is
binary64 HPL LCG seed 100 in column-major order. The solve alone is timed;
regeneration, norms and verification are outside the timed region. The
residual criterion is exactly HPL's strict normalized residual < 16, using
HPL machine epsilon 2^-53, not DBL_EPSILON (2^-52).

The implementation includes the left-looking, Crout and right-looking leaf
and recursive panel algorithms, HPL's recursive NBMIN/NDIV splitting rule,
partial pivot selection, row swaps, reciprocal column scaling, unit-lower
triangular block solves, Schur updates (including b), and upper triangular
back substitution. The driver sweeps all deck lists in original order.
The leading dimension follows HPL's alignment and non-power-of-two rule.

The source run launches one rank on a 1x1 grid. In this serial implementation
broadcast, inter-rank swap/equilibration and lookahead overlap reduce to
local execution. Transposed panel storage options use the same column-major
logical factors. The original controls are parsed and validated; they affect
the original variant label where applicable. Multi-rank grids are rejected.
The whole matrix row permutation is applied immediately, including prior L
columns, rather than collecting distributed swaps. Floating operation order
can differ from vendor BLAS, so residual numbers need not be bit-identical.
HPL's result table, solve timestamps, residual label, PASSED/FAILED and final
test counts are retained; the introductory hardware banner is serial-specific.
Failures return a nonzero exit status.

`./main path/to/deck.dat` runs an explicitly supplied deck. `make check`
uses an independent long-double Householder QR oracle (never a second LU
call as an oracle) across 1512 cases, plus a known solution requiring pivoting,
singular detection and N=0. The QR solution comparison uses the required
1e-3*max(1,abs(expected)) tolerance; every random case also meets HPL's
unmodified normalized residual threshold 16. These checks are distinct from
the original standard run.

Recorded evidence and the exact-source generator audit harness live in
`.porting-state/porting_logs/hpl-serial` at the repository root. The original
standard workload is roughly 19.8 trillion operations and 4.83 GB matrix
storage per solve. After an initial bounded timeout, both original standard
solves completed and passed the unchanged residual threshold; each reported
normalized residual `4.07677049e-3`. CUDA
comparison is unavailable on this host (no nvcc, NVIDIA installation,
nvidia-smi, or built xhpl); there is no hpl-omp directory.
