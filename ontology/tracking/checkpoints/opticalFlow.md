# opticalFlow Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

opticalFlow benchmark with cuda, hip, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/opticalFlow-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/opticalFlow-cuda/common.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/opticalFlow-cuda/flowCUDA.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/opticalFlow-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/opticalFlow-hip/common.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/opticalFlow-hip/flowGold.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/opticalFlow-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/opticalFlow-omp/addKernel.hpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/opticalFlow-omp/common.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/opticalFlow-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/opticalFlow-serial/addKernel.hpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
