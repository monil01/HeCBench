# particle-diffusion Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

particle-diffusion benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/particle-diffusion-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/particle-diffusion-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/particle-diffusion-cuda/motionsim.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/particle-diffusion-hip/motionsim.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/particle-diffusion-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/particle-diffusion-omp/motionsim.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/particle-diffusion-serial/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/particle-diffusion-serial/motionsim.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/particle-diffusion-sycl/motionsim.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
