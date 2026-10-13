# Serial all-pairs shortest paths

`make fetch-data` downloads the original CollegeMsg ECL graph from its author's
site. `make run` retains the original `CollegeMsg.egr 1000` arguments.
The scalar 32-bit Floyd-Warshall recurrence retains the padded matrix,
duplicate-edge handling and initialization/repetition ordering. Unreachable
intermediate vertices are skipped: nonnegative distances are capped at
INT_MAX/2, so this guard is mathematically exact and avoids redundant work.

The independent all-source Dijkstra check reports `results match`. Additional
independent Bellman-Ford/Dijkstra tests cover 96 graphs and a hand-calculated
matrix. The full original 1000-repetition workload passes on the downloaded
1899-node, 20296-edge graph. CUDA comparison is unavailable on this host;
no accelerator verification is claimed.
