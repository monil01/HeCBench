# sampling Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

sampling benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/sampling-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/sampling-cuda/kernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/sampling-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/sampling-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/sampling-hip/kernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/sampling-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/sampling-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/sampling-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/sampling-serial/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/sampling-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/sampling-sycl/kernels.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
