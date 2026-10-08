# atomicReduction Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

atomicReduction benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/atomicReduction-cuda/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicReduction-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicReduction-hip/reduction.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicReduction-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicReduction-omp/reduction.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicReduction-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicReduction-serial/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicReduction-sycl/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicReduction-sycl/reduction.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
