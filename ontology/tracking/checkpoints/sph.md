# sph Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

sph benchmark with cuda, hip, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/sph-cuda/common.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/sph-cuda/fileio.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/sph-hip/common.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/sph-hip/fileio.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/sph-omp/fileio.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/sph-omp/fluid.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/sph-serial/fileio.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/sph-serial/fluid.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/sph-sycl/fileio.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/sph-sycl/fluid.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
