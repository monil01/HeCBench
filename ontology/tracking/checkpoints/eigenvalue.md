# eigenvalue Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

eigenvalue benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/eigenvalue-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/eigenvalue-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/eigenvalue-cuda/kernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/eigenvalue-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/eigenvalue-hip/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/eigenvalue-hip/kernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/eigenvalue-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/eigenvalue-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/eigenvalue-omp/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/eigenvalue-omp/kernels.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/eigenvalue-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
