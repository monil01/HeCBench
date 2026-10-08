# chemv Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

chemv benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/chemv-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/chemv-cuda/kernel.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/chemv-cuda/kernel.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/chemv-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/chemv-hip/kernel.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/chemv-hip/kernel.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/chemv-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/chemv-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/chemv-omp/kernel.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/chemv-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/chemv-sycl/kernel.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
