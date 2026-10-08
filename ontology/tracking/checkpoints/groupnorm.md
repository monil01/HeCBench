# groupnorm Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

groupnorm benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/groupnorm-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/groupnorm-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/groupnorm-cuda/common.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/groupnorm-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/groupnorm-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/groupnorm-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/groupnorm-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
