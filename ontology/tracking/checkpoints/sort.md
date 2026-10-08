# sort Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

sort benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/sort-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/sort-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/sort-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/sort-hip/sort_bottom_scan.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/sort-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/sort-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/sort-omp/sort_bottom_scan.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/sort-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/sort-serial/sort_bottom_scan.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/sort-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
