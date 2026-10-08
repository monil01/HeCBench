# stencil1d Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

stencil1d benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/stencil1d-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/stencil1d-cuda/stencil_1d.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/stencil1d-hip/stencil_1d.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/stencil1d-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/stencil1d-omp/stencil_1d.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/stencil1d-serial/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/stencil1d-serial/stencil_1d.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/stencil1d-sycl/stencil_1d.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
