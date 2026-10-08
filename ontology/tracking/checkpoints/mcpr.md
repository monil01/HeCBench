# mcpr Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

mcpr benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/mcpr-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/mcpr-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/mcpr-cuda/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/mcpr-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/mcpr-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/mcpr-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/mcpr-omp/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/mcpr-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/mcpr-sycl/kernels.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
