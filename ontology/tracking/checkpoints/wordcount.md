# wordcount Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

wordcount benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/wordcount-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/wordcount-cuda/wc.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/wordcount-hip/wc.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/wordcount-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/wordcount-omp/wc.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/wordcount-serial/wc.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/wordcount-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/wordcount-sycl/README` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
