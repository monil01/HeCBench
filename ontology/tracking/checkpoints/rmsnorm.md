# rmsnorm Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

rmsnorm benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/rmsnorm-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/rmsnorm-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/rmsnorm-cuda/common.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/rmsnorm-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/rmsnorm-hip/common.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/rmsnorm-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/rmsnorm-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/rmsnorm-omp/common.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/rmsnorm-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/rmsnorm-serial/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/rmsnorm-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
