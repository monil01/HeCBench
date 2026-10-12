# sssp serial port checkpoint

Status: committed
Target: host-only C++ serial reference
Source reference: `src/sssp-cuda/`

## Implementation

- Added `src/sssp-serial/main.cpp`.
- Preserved the documented graph format: node/edge counts and source, CSR node ranges, then destination/weight edge pairs.
- Preserved `-f` input and `-c` comparison-file options; serial output validation uses the CUDA verifier's node/cost format.
- Replaced CUDA frontier/atomic processing with deterministic sequential Dijkstra.
- Added a small five-node fixture because the repository contains only the CUDA data DVC pointer, not the graph archive.

## Verification

- `make -C src/sssp-serial clean` passed.
- `make -C src/sssp-serial` passed with `g++ -std=c++17 -Wall -Wextra -O3`.
- `make -C src/sssp-serial run` passed and emitted `PASS`.
- `src/sssp-serial/main -f src/sssp-serial/input/sssp_input.dat -c src/sssp-serial/input/sssp_output.dat -w 1 -r 2` passed and emitted `PASS`.
- Direct CUDA cross-run was unavailable because `src/sssp-cuda/data.tar.gz` is absent; manual source comparison and exact fixture validation were recorded in the manifest.

## Commit

Commit subject: `Add serial reference for sssp`

Unrelated pre-existing worktree changes were left untouched.
