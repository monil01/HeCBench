# lud Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

lud benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/lud-cuda/lud.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/lud-cuda/lud_kernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/lud-hip/lud.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/lud-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/lud-omp/lud.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/lud-sycl/lud.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
