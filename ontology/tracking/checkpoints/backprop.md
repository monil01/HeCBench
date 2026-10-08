# backprop Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

backprop benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/backprop-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/backprop-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/backprop-cuda/backprop.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/backprop-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/backprop-hip/backprop.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/backprop-hip/facetrain.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/backprop-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/backprop-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/backprop-omp/backprop.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/backprop-omp/facetrain.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/backprop-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
