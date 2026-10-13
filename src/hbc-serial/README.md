# hbc serial reference

Plain C++17 CPU translation of the CUDA hybrid betweenness-centrality
benchmark. `make run` preserves the original input, verification flag, and
score output filename. It retrieves the original public DVC archive if the
graph is absent, checks MD5 `150f618aa33568b1b8c1c857b6e8a3ac`, and extracts
`graphs/breast_coexpress.txt` (7,819 nodes, 195,928 undirected edges).
The archive and extracted data are ignored build inputs, not synthetic data.

All sources run once by default. `-k`/`--approx` selects distinct source
vertices using the original unseeded C `rand()` stream, visits the selection
in sorted order, and does not rescale approximate scores. SNAP `.txt`/`.edge`
IDs retain lexicographic mapping and sorted CSR adjacency. METIS `.graph`
retains numeric adjacency order and isolated vertices.

The computation preserves integer distances, unsigned 64-bit path counts,
float dependencies and scores, successor accumulation, division by two,
512 diameter samples, bitonic median sorting after 1,024 sources, and the
hybrid full-edge traversal for frontiers/dependency levels above 512.
Source scheduling is deterministic ascending order; CUDA atomic scheduling
is necessarily replaced by ordinary sequential additions. The verifier is
the original CPU predecessor-update algorithm, implemented separately from
the production successor algorithm. It reports the original RMS/maximum
errors and rejects any nonfinite result or score outside
`abs(actual-expected) <= 1e-3 * max(1, abs(expected))`. The source itself
reported errors without prescribing a tolerance.

Kernel timing excludes normalization and verification. Total serial timing
includes normalization, as the original GPU-wrapper total timing did. GPU
device-identification lines are omitted; the total GPU timing label becomes
`Time for serial execution`. No GPU, threading, OpenMP, SIMD intrinsics, or
external numerical libraries are used.

Accuracy evidence and independent exhaustive shortest-path smoke fixtures
are recorded in `.porting-state/porting_logs/hbc-serial/`. The original CUDA
directory remains read-only. Its unchanged CPU implementation is separately
compiled for a standard-dataset score comparison. CUDA execution is unavailable
on the validation host; no hbc OpenMP implementation exists.
