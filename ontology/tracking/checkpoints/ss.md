# ss Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

ss benchmark with cuda, hip, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/ss-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/ss-cuda/StringSearch.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/ss-cuda/kernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/ss-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/ss-hip/StringSearch.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/ss-hip/kernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/ss-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/ss-omp/StringSearch.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/ss-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/ss-serial/StringSearch.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/ss-serial/main` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
