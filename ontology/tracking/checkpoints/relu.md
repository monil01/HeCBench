# relu Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

relu benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/relu-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/relu-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/relu-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/relu-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/relu-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/relu-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/relu-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/relu-serial/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/relu-serial/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/relu-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
