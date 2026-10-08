# merge Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

merge benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/merge-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/merge-cuda/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/merge-cuda/COPYRIGHT` - Primary source evidence for implementation features and benchmark behavior.
* `src/merge-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/merge-hip/COPYRIGHT` - Primary source evidence for implementation features and benchmark behavior.
* `src/merge-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/merge-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/merge-omp/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/merge-omp/COPYRIGHT` - Primary source evidence for implementation features and benchmark behavior.
* `src/merge-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/merge-sycl/kernels.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
