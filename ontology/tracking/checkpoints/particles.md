# particles Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

particles benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/particles-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/particles-cuda/bitonicSort.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/particles-cuda/bitonicSort_kernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/particles-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/particles-hip/bitonicSort.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/particles-hip/bitonicSort_kernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/particles-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/particles-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/particles-omp/bitonicSort.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/particles-omp/bitonicSort_kernels.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/particles-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
