# spmv serial port checkpoint

Status: verified
Agent: codex

## Changes

Added `src/spmv-serial/main.cpp`, `Makefile`, `CMakeLists.txt`, and
`manifest.json`. The implementation preserves deterministic matrix/vector
initialization and verifies dense reference, CSR, and COO SpMV on the host.

## Verification

`make clean && make && ./main 4096 64 3` passed with both CSR and COO error
rates below `1e-5` and emitted `PASS`.

## Scope

Only `spmv` serial files are intended for the benchmark commit. Existing
unrelated worktree changes were preserved.
