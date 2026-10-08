# hmm Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

hmm benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/hmm-cuda/HiddenMarkovModel.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/hmm-cuda/ViterbiCPU.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/hmm-hip/HiddenMarkovModel.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/hmm-hip/ViterbiCPU.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/hmm-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/hmm-omp/HiddenMarkovModel.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/hmm-omp/ViterbiCPU.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/hmm-sycl/HiddenMarkovModel.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/hmm-sycl/ViterbiCPU.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
