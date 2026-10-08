# pso Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

pso benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/pso-cuda/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/pso-cuda/kernel.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/pso-cuda/kernel_cpu.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/pso-hip/kernel_gpu.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/pso-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/pso-omp/kernel_gpu.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/pso-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/pso-sycl/kernel_gpu.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
