# compute-score Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

compute-score benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/compute-score-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/compute-score-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/compute-score-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/compute-score-hip/options.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/compute-score-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/compute-score-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/compute-score-omp/options.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/compute-score-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/compute-score-sycl/options.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
