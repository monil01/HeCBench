# extrema Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

extrema benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/extrema-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/extrema-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/extrema-cuda/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/extrema-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/extrema-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/extrema-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/extrema-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/extrema-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
