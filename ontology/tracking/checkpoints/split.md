# split Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

split benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/split-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/split-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/split-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/split-hip/verify.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/split-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/split-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/split-omp/verify.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/split-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/split-serial/verify.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/split-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/split-sycl/verify.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
