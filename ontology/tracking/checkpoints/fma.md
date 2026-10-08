# fma Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

fma benchmark with cuda, hip, julia, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/fma-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/fma-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/fma-cuda/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/fma-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/fma-hip/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/fma-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/fma-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/fma-sycl/kernels.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
