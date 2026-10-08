# tissue Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

tissue benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/tissue-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/tissue-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/tissue-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/tissue-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/tissue-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/tissue-omp/reference.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/tissue-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/tissue-serial/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/tissue-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
