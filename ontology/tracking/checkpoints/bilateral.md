# bilateral Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

bilateral benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/bilateral-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/bilateral-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/bilateral-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/bilateral-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/bilateral-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/bilateral-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/bilateral-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/bilateral-serial/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/bilateral-serial/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/bilateral-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
