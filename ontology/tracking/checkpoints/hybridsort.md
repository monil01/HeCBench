# hybridsort Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

hybridsort benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/hybridsort-cuda/bucketsort.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/hybridsort-cuda/bucketsort.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/hybridsort-hip/bucketsort.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/hybridsort-hip/bucketsort.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/hybridsort-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/hybridsort-omp/bucketsort.c` - Primary source evidence for implementation features and benchmark behavior.
* `src/hybridsort-omp/bucketsort.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/hybridsort-sycl/bucketsort.c` - Primary source evidence for implementation features and benchmark behavior.
* `src/hybridsort-sycl/bucketsort.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
