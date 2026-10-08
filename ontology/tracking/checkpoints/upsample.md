# upsample Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

upsample benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/upsample-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/upsample-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/upsample-cuda/common.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/upsample-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/upsample-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/upsample-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/upsample-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/upsample-serial/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/upsample-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
