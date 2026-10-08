# reaction Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

reaction benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/reaction-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/reaction-cuda/kernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/reaction-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/reaction-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/reaction-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/reaction-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/reaction-omp/kernels.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/reaction-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/reaction-serial/kernels.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/reaction-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/reaction-sycl/kernels.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
