Plain serial C++17 Boolean matrix factorization, derived from the GPL-3.0
cuBool implementation in `../bmf-cuda/`. All computation uses one CPU thread.
The authoritative algorithm is the uint32 CUDA path; the checked-in CPU path
has different initialization and stopping semantics and a `std::std` typo.

Build and run:

```
bash fetch-data.sh
make
make run
make smoke
```

`make run` preserves the original arguments exactly:
`data/MNIST.in -r 8 -l 112 -i 10000 --seed 123 --stuck 10000`.
It is a substantial serial workload. `make smoke` is explicitly a separate
5-by-7 fixture, not a replacement for the standard dataset or standard run.
No arguments prints the available options and exits 1, as in the source.
All original numeric options and defaults are supported; malformed arguments,
out-of-bounds coordinates, and unsafe zero intervals are rejected.
Factor dimension must be 1 through 32 for the uint32 representation.

Dataset provenance: the source README explicitly points to
https://github.com/Funatiq/cuBool . The exact `data/MNIST.in` file has
9,360,461 bytes, dimensions 10001 by 785, and 1,052,359 coordinate entries.
Its upstream Git blob is `7308e593aa59776d22be3c2593a908a0d6c136b1`.
SHA-256: `8f27cb404101e4765d09a73fbfa6a96e6d52476fa783d63ea76c26ed689f1b7f`.
`fetch-data.sh` verifies this checksum before installing a direct download
within this port's data directory. There is no archive extraction or DVC
pointer for bmf. Input coordinates are zero based. Duplicate entries preserve
the source's declared-entry density and Boolean OR storage semantics.

The computation preserves the fast KISS32 sequence, density-based
initialization, one/many bit flips, pass-by-value RNG states in flip/Metropolis
helpers, alternating A-row/B-column updates, weighted false negatives,
temperature and weight reductions, best-factor selection by final unweighted
Hamming distance, and all run distances. Update counts round to 16, wrap in
the dimension padded to 16, and skip padded rows, matching CUDA launches.
Host stopping distance refreshes every 100 iterations, including source
stuck-count behavior and source iteration-counter reporting. Reduction of
weight does not retrospectively reweight the running distance, matching the
CUDA driver. The source `test` argument still generates its prescribed
5000-by-5000 matrix with seed 42 and four RNG AND operations per factor row.

Explicit serial deviations: experiment seeds are assigned in run order,
eliminating the source's nondeterministic two-slot OpenMP seed interleaving;
all run logs refer to slot 0. Float errors accumulate in row order rather
than CUDA warp/atomic order. Standard unit-weight integer counts are exact
at this dataset size. Fractional annealed weights can change rounding order;
no CUDA trajectory equivalence is claimed without an accelerator comparison.
Elapsed time uses `steady_clock`, labeled `CPUKERNELLOOP`, and covers the
same `runMultiple` region (including factor initialization and its progress
prints), excluding dataset I/O, final confusion calculation, and output I/O.
GPU device/allocation messages are replaced by CPU initialization messages.
The source's output filenames, six-digit values, factor rows (low bit first),
and confusion/precision/recall/F1 labels are preserved. Zero denominators
retain source IEEE NaN semantics. Output failures return nonzero.

An added final self-check compares computed Hamming distance with independent
integer confusion counts, retaining the source CPU check's strict absolute
`abs(error-reference) < 1e-3`. Failure emits FAIL and exits nonzero.
Density zero is explicitly initialized to zero instead of converting log(0)
to int. Unsigned shifts and carry-bit extraction remove source undefined or
implementation-defined signed operations while preserving bit patterns.

Independent checks:

```
python3 oracle.py ./main /absolute/private/evidence/trajectory
g++ -O3 -std=c++17 -Wall -Wextra accuracy.cpp -o /absolute/private/evidence/accuracy
/absolute/private/evidence/accuracy input.in factor_A.data factor_B.data distances.txt
```

The Python oracle independently simulates the optimization using dense latent
Boolean vectors, explicitly wrapped arbitrary-precision RNG integers, and
binary32 arithmetic. It checks exact factor trajectories and all run distances
on multiple small cases. The C++ oracle reconstructs the Boolean product
from the written dense factors without packed bit operations, validates
dimensions/nonzero counts, and checks the minimum saved run distance against
its dense error. Comparisons of rounded textual distances use
`abs(actual-reference) <= 1e-3 * max(1, abs(reference))`; factor bits and
confusion counts must agree exactly. Neither check weakens source tolerances.

Evidence and CUDA availability are recorded privately under
`.porting-state/porting_logs/bmf-serial/` at the repository root. The global
coverage verifier is not invoked: it runs `make clean` on reference directories
and writes shared evidence even with `--no-record`, violating this task's
read-only reference and private ownership constraints. CUDA compilation is
instead attempted with an output path inside this benchmark's private logs.
