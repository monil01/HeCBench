# blockAccess Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

blockAccess benchmark with cuda, hip, julia, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/blockAccess-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/blockAccess-cuda/block_load.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/blockAccess-cuda/block_store.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/blockAccess-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/blockAccess-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/blockAccess-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/blockAccess-sycl/block_load.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/blockAccess-sycl/block_store.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
