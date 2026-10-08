# lr Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

lr benchmark with cuda, hip, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/lr-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/lr-cuda/kernel.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/lr-cuda/linear.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/lr-hip/linear_par.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/lr-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/lr-omp/kernel.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/lr-omp/linear.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/lr-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/lr-sycl/.gitignore` - Primary source evidence for implementation features and benchmark behavior.
* `src/lr-sycl/README` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
