# interval Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

interval benchmark with cuda, hip, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/interval-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/interval-cuda/cpu_interval.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/interval-cuda/cuda_interval_lib.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/interval-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/interval-hip/gpu_interval.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/interval-hip/hip_interval_lib.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/interval-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/interval-omp/gpu_interval.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/interval-omp/gpu_interval_lib.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/interval-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/interval-sycl/gpu_interval.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
