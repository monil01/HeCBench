Plain serial reference for Stochastic Shotgun Search
==================================================

Build with a C++17 host compiler and GSL (the original CPU dependency):

    make
    make run
    make check

For GSL outside the system prefix, pass `GSL=/path/to/prefix` to make.
`make run` retains the original command `GSL_RNG_SEED=123 ./main f9_n150_p50`.
GSL processes the environment seed, then the source explicitly seeds its RNG
with 314159265 and generates the original per-mode seeds. `Real` remains float
and graph/partition indices remain short. No parallel or accelerator APIs are
used. The search, likelihoods, Jeffreys integration, decomposability tests,
local moves, split/merge lookahead, mode breaks, global jumps, feature lists,
and restart implementations are retained from the CUDA source's CPU path.

The entry point follows the CUDA benchmark's configuration: the best-model
list is disabled, `maxNmodes` is 2, and the restart termination check is
`nmodes > maxNmodes-1`, so one mode is completed. Merely undefining USE_GPU
in the original would change these settings and execute two modes with a
best-model list; this port deliberately preserves the CUDA standard run.
Results are written to `RES/<dataset>_modes_CPU.txt`, with the original numeric
format. Timing retains the `final: wall_time=... (s)` line and measures only
the search loop, excluding initial xi scan and output serialization.

The standard dataset and initialization are copied from `sss-cuda/DATA`;
only CRLF line endings have been normalized. All numeric tokens are exact.
The distinct `smoke_subset` input contains six columns and four observations
from each of the three original clusters. It is only for small smoke runs:

    GSL_RNG_SEED=123 ./main smoke_subset

`make smoke` builds and runs that search with address, undefined-behavior and
leak sanitizers. `make accuracy-sanitize` also builds the independent verifier
with sanitizers; run it after a completed standard search.

`make check` expects a completed standard result file. It uses independent
simplicial elimination to exhaustively check all five-vertex chordal graphs,
pivoted dense determinants and long-double perfect-elimination factorization
to check graph scores, raw second moments to check standard-data marginals,
and transformed finite Simpson quadrature to check Jeffreys integrals and
rescore the final standard result. The verifier never invokes the search as
its oracle. Comparisons use `1e-3*max(1,abs(expected))`; original GSL integration
absolute/relative tolerances remain `1e-7`.

Memory-only corrections to the inherited CPU code include matched array
deallocation, release of replaced likelihood arrays and rejected proposals,
guarding the unchanged-edge candidate's nonexistent index, bounded restart
seed access, and final ownership cleanup. They preserve arithmetic, RNG
consumption, and candidate order.

CUDA runtime comparison is unavailable on the validation host: there is no
nvcc or sss-omp sibling. Original sources are read-only; no coverage verifier
that might clean them was invoked. See the per-benchmark porting manifest and
checkpoint for commands, failures, and full validation results.
