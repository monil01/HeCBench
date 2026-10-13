Serial ECL-CC reference

The standard workload is unchanged: `make run` executes
`./main delaunay_n24.egr 100`. Supply the original ECLgraph dataset at that
path (`make fetch-data` downloads the original graph). The coordinator downloaded
the exact 469,761,684-byte graph and the unchanged 100-repeat standard run passed,
with one connected component. Downloaded data is ignored by Git.

`make check` independently validates computed minimum-vertex component IDs
using iterative graph traversal. `make run-smoke` generates and runs the
explicitly separate `smoke-only-components.egr` fixture (451 nodes, 2376 CSR
entries, four components). That fixture exercises low, medium and high degree
processing and is not the standard delaunay workload. It contains a 40-node
clique, a 401-node star with its center at vertex 440, a nine-node chain and
one isolated vertex. Its generator seed is 20261013. Production computation
is deterministic and reads graph data; it uses no random initialization.

Input format matches `src/mis-cuda/graph.h`: native 32-bit integer node count,
CSR-entry count, node_count+1 offsets, CSR neighbors, and optional ignored
integer edge weights. ECL-CC assumes an undirected graph stored symmetrically.
Negative neighbor IDs and nonpositive repeats are rejected explicitly.

All source stages are present: first-smaller-neighbor initialization,
low/medium/high degree processing, root hooking, pointer jumping, flattening,
component counting and independent verification. Host sequential parent
updates replace atomic retries. The independent verifier is iterative to
avoid the source's recursive stack limit and additionally checks canonical
minimum vertex IDs. Setup, I/O and verification are outside actual timing.
The GPU configuration lines are omitted; the timing label identifies serial
execution. Failed verification returns nonzero. See LICENSE for provenance.
