# bonds Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

bonds benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/bonds-cuda/bondsEngine.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/bonds-cuda/bondsKernelsCpu.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/bonds-hip/bondsEngine.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/bonds-hip/bondsKernelsGpu.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/bonds-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/bonds-omp/bondsEngine.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/bonds-omp/bondsKernelsGpu.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/bonds-sycl/bondsEngine.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/bonds-sycl/bondsKernelsCpu.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
