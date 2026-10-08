# laplace3d Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

laplace3d benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/laplace3d-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/laplace3d-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/laplace3d-cuda/kernel.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/laplace3d-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/laplace3d-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/laplace3d-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/laplace3d-omp/kernel.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/laplace3d-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/laplace3d-serial/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/laplace3d-serial/kernel.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/laplace3d-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
