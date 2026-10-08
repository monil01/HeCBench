# cfd Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

cfd benchmark with cuda, hip, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/cfd-cuda/euler3d.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/cfd-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/cfd-hip/euler3d.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/cfd-omp/euler3d.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/cfd-sycl/euler3d.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
