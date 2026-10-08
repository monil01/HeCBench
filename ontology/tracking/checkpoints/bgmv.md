# bgmv Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

bgmv benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/bgmv-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/bgmv-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/bgmv-cuda/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/bgmv-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/bgmv-hip/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/bgmv-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/bgmv-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/bgmv-omp/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/bgmv-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/bgmv-sycl/kernels.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
