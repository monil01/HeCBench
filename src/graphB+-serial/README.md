Plain C++ CPU reference for graphB+
=================================

`make data` downloads the exact object named by
`../graphB+-cuda/graph.tar.gz.dvc`, verifies MD5
`6e794be5f5af14cd6f104f3a44a7219b` and size 29,537 bytes, and safely
extracts only `graph.csv` here. Dataset SHA-256:
`0b762e089aa001afd9d10571e9a082fe5325ba8dd367a2719837a5b77fc7b747`.
No fabricated dataset is used for the standard run. Extracted data and binaries
are ignored; rebuild/retrieve them with the commands below.

```
make data
make clean
make
make run
make smoke
```

The unchanged standard positional CLI is
`./main input_file_name iteration_count output_file_name`.
`make run` uses `graph.csv 10000 output`; separate `make smoke` uses
`graph.csv 3 smoke-output`. `CC`, `OPTIMIZE`, `DEBUG`, `VERIFY`,
`EXTRA_CFLAGS`, `LDFLAGS`, and `LAUNCHER` are supported. As in CUDA,
`VERIFY=no` is the default. Rebuild with `make -B VERIFY=yes` to enable
source structural self-checks. Bounds and input/output safety checks remain
active. CMake defines the local `graphB+-serial` executable with C++17.

The translation retains the source graph reader's first-seen ID assignment,
deduplication, invalid-edge filtering, largest input component (lower first-seen
representative wins ties), CSR ordering and `std::partial_sort` root selection.
Each iteration performs hash-ranked BFS parenting (signed 32-bit hash ordering),
subtree counting and labeling, source warp-equivalent adjacency partitioning,
fundamental-cycle tree-path balancing, positive-edge union-find, largest balanced
component selection (higher representative wins ties), quotient-edge Bellman-Ford,
and even-hop majority accumulation. Counters follow reordered edges. Zero-weight
edges behave as positive. Only the lower internal-ID direction of each non-tree
edge gets a balanced sign, matching the source; the other copy remains negative
and is not emitted. Initial input signs never change.

All computation is serial. Initialization/allocation, input parsing, root sorting,
CSV output and independent verification are outside the measured iteration loop.
The steady-clock runtime is real wall time; its label and float formatting match
the original. Kernel-stage initialization and optional source self-checks are
inside the timed loop. Output headers, percentages, first ten node counts, depth
statistics and integer-truncated average depth match the source.

Independent validation (replace LOG_DIR with an owned private log directory):

```
python3 verify.py --log-dir LOG_DIR
PYTHONDONTWRITEBYTECODE=1 python3 check_builds.py --log-dir LOG_DIR
```

`verify.py` builds with `VERIFY=yes`, runs the full standard dataset and separate
smoke/root-wrap/analytic fixtures, compares every CSV value using exactly
`abs(actual-reference) <= 1e-3*max(1,abs(reference))`, and checks every unrounded
integer counter exactly. `oracle.cpp` independently uses BFS distance layers and
exhaustive parent ranking, tree-root sign potentials, flood-fill positive
components and quotient BFS instead of the port's subtree intervals, path walks,
union-find and Bellman-Ford. Only preprocessing and root sorting are shared;
analytic fixtures independently check zero weights, negative signs and ties.
Optional `GRAPHB_RAW_COUNTS=filename` writes all unrounded counters after timing
without changing the original CLI or normal stdout. It is used by the checker.
Synthetic fixtures are validation-only and never replace standard data.

The repository coverage tool is insufficient here: it strips numeric values,
does not check output CSV files, and cleans/rebuilds source directories. These
checks use numeric/keyed CSV comparison and attempt CUDA compilation read-only
with its output in the private logs. CUDA could not be built on this host because
`nvcc` is absent; `nvidia-smi` is also absent, so GPU/driver availability is
unverified. There is no claimed CUDA numerical match.

Deliberate portability repairs: safe dynamically allocated `getline` header
buffer (the CUDA reader passes a stack buffer); reject empty/oversized graphs,
invalid iteration counts and output failures instead of undefined behavior;
defined uint32 wrapping for seed/hash arithmetic; int64 depth sum to avoid
overflow while preserving integer average division. Device diagnostics are
omitted. Equal-degree root ordering retains the source host standard-library
algorithm, whose tie ordering may vary across C++ library implementations.
The original BSD license is retained in LICENSE.
