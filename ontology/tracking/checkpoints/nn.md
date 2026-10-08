# nn Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

nn benchmark with cuda, hip, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/nn-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/nn-cuda/nearestNeighbor.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/nn-hip/nearestNeighbor.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/nn-hip/nearestNeighbor.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/nn-omp/nearestNeighbor.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/nn-omp/nearestNeighbor.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/nn-sycl/nearestNeighbor.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/nn-sycl/nearestNeighbor.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
