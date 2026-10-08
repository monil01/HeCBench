# degrid Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

degrid benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/degrid-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/degrid-cuda/degrid.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/degrid-cuda/kernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/degrid-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/degrid-hip/degrid.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/degrid-hip/kernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/degrid-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/degrid-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/degrid-omp/degrid.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/degrid-omp/kernels.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/degrid-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
