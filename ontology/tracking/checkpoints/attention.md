# attention Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

attention benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/attention-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-cuda/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-hip/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-sycl/kernels.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
