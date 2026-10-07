# accuracy Ontology Checkpoint

Status: complete
Agent: codex-main

## Scope

Logical benchmark: `accuracy`

Owned files:

* `ontology/benchmarks/accuracy.yaml`
* `ontology/tracking/checkpoints/accuracy.md`

## Evidence Plan

Read `benchmarks.yaml` entry and the primary source/build files under:

* `src/accuracy-cuda/`
* `src/accuracy-hip/`
* `src/accuracy-julia/`
* `src/accuracy-mojo/`
* `src/accuracy-omp/`
* `src/accuracy-rust/`
* `src/accuracy-serial/`
* `src/accuracy-sycl/`
* `src/accuracy-triton/`

## Progress

* Claimed benchmark in `ontology/tracking/worklist.yaml`.
* Created restart checkpoint before source inspection.
* Read `benchmarks.yaml` metadata and primary implementation files for CUDA,
  HIP, OpenMP, SYCL, Julia CUDA, Rust cudarc, Mojo GPU, Triton, and serial.
* Wrote `ontology/benchmarks/accuracy.yaml`.
* Regenerated single-record derived indexes under `ontology/indexes/`.
* Validated source paths, JSONL syntax, and controlled-vocabulary terms.

## Classification Notes

`accuracy` is a dense top-k classification accuracy counter over an
`nrows * ndims` float32 matrix and an int32 label vector. The primary
accelerator variants perform per-row scans, block/group reductions, and a
global atomic count update. The CUDA and HIP variants contain two named
kernels; the serial and Mojo variants use one row-oriented kernel path.

Resource bias is classified as `memory-bound` because each row performs simple
comparisons and integer increments over a large dense row with low arithmetic
intensity. Branch divergence is `medium` due to data-dependent comparisons.

## Validation

Validation passed with a local PyYAML-based check:

* all listed source directories and evidence paths exist;
* controlled vocabulary terms used by the record are defined;
* `ontology/indexes/benchmarks.jsonl` parses as JSONL.

## Open Questions

* The Rust and Triton ports use different host-side random generation than the
  C++ reference, but each validates against its own generated input.
