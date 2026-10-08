# lci Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

lci benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/lci-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/lci-cuda/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/lci-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/lci-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/lci-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/lci-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/lci-omp/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/lci-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/lci-serial/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/lci-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/lci-sycl/kernels.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
