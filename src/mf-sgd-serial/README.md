# mf-sgd plain serial reference

Build with `make`; `make run` uses the exact arguments in upstream
`https://github.com/cuMF/cumf_sgd/blob/master/data/netflix/run.sh`:
`-g 1 -l 0.05 -a 0.08 -b 0.3 -u 1 -v 1 -x 1 -y 1 -s 750 -k 128 -t 20`.
Put the original binary ratings at `data/netflix/netflix_train.bin`.
The CUDA local Makefile has no run target and benchmarks.yaml has no test
metadata. The HIP wrapper delegates to this external Netflix script.
No synthetic input is substituted for that standard workload.

Each input record is native int32 user, int32 item, float32 rating (12 bytes).
As in the original, a path with existing suffixes 0 through 79 reads those
shards in ascending order instead of the unsuffixed file. Model output is
four int32 fields (0, users, items, factors), float32 mean/standard deviation,
then row-major float32 P and Q. Options and defaults match sgd.h/main.cpp:
80 factors, 12 logical workers, 30 epochs, regularization 0.05, alpha/beta
0.01, additive learning rate 0, and all grid dimensions 1. `-s` rounds up
to a multiple of four. `-g` remains a printed compatibility option; `-p`
remains accepted and printed but unused, as in the original training code.
There is no source evaluation or PASS/FAIL stage to omit.

Stages preserved: double-precision rating statistics; ID permutation;
in-place grid partitioning; float32 rating and regularization normalization;
binary16 initialization (LCG seed 5551212); 128-record sampled batches per
logical worker per epoch per grid; dynamic learning rates; simultaneous
regularized P/Q updates from old factors; binary16 round-to-nearest-even
storage; half-to-float conversion; model rescaling; inverse ID permutation;
binary model serialization. Stage timing includes the same host computation
boundaries as the original, including initialization and conversion within
the update stage, with I/O and model serialization separately outside it.

Required serial interpretations (P1): the GPU uses random_device for maps
and partition scheduling despite srand(123), so its permutations are not
reproducible. This port uses mt19937(123) for each map and the grid scheduler.
The initializer aliases LCG states across GPU threads; initialization visits
indices in ascending order. Hogwild updates race on factors; each epoch
visits batches then logical workers in ascending order. There are no actual
threads. Both grid levels retain every update, with resident host vectors
replacing the double-buffered device transfer bookkeeping. Subgrids are
visited in local_id order, matching the source global_*_list indexing.
These choices cannot reproduce a nondeterministic GPU trajectory exactly.

The original defaults to k=80 but unconditionally accesses 128 elements
per factor vector. This port safely supports the default and other positive
k values by extending the same lane grouping over the requested factors;
k=128 preserves the kernel's four products per lane and reduction tree.
CUDA contraction is represented by explicit standard-library FP32 fma.
The original mean/std_dev model bias is retained (including infinity for a
constant nonzero rating dataset); the normalization denominator still clamps
at 1e-4. The serial variance is also clamped at zero before sqrt; CUDA does
not apply that negative-variance cancellation safeguard. Standard integral
Netflix ratings are nondegenerate. Ratings are not centered and model bias is
not included in the trained dot-product prediction, matching the source.
CUDA initializes 768 RNG threads into a 752-state standard allocation before
its bounds test; the serial implementation initializes only valid states.
These defined-behavior choices are P1, not bitwise CUDA equivalence claims.
Malformed records and I/O errors return nonzero instead of silently
returning success. Model saving uses direct truncation rather than a shell rm.

`make smoke` uses distinct synthetic inputs. `check.py` computes expected
factor values with independent Python scalar double equations, math.fsum,
and Python's binary16 codec, then compares every emitted factor using
`abs(actual-expected) <= 1e-3*max(1,abs(expected))`. It also exercises defaults,
shards, single-level and two-level grids, empty grids, and malformed inputs.
The standard dataset is external and has no local DVC pointer. It was recovered
from the public DaCapo GraphChi archive and converted with the upstream cuMF
converter. All 99072112 triples independently match the original ALS arrays.
See data/netflix/PROVENANCE.md and fetch.sh for checksums and reproduction.
The unchanged full20-epoch standard is in progress; no completion is claimed.
Additional independent five-user/four-item math checks passed1152 factors at
the unchanged1e-3 bound, and an unused-row-zero model check is prepared. These
bounded checks do not establish full stochastic GPU trajectory equivalence.
