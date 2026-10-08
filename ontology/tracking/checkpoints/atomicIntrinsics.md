# atomicIntrinsics Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

atomicIntrinsics benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/atomicIntrinsics-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicIntrinsics-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicIntrinsics-cuda/kernel.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicIntrinsics-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicIntrinsics-hip/main-um.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicIntrinsics-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicIntrinsics-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicIntrinsics-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicIntrinsics-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicIntrinsics-sycl/kernel.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/atomicIntrinsics-sycl/main-um.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
