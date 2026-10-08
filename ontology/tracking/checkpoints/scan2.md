# scan2 Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

scan2 benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/scan2-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/scan2-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/scan2-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/scan2-hip/scan.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/scan2-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/scan2-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/scan2-omp/scan.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/scan2-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/scan2-serial/scan.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/scan2-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/scan2-sycl/scan.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
