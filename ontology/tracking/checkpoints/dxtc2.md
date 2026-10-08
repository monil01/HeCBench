# dxtc2 Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

dxtc2 benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/dxtc2-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/dxtc2-cuda/dds.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/dxtc2-cuda/helper_math.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/dxtc2-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/dxtc2-hip/dds.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/dxtc2-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/dxtc2-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/dxtc2-omp/block.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/dxtc2-omp/block.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/dxtc2-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/dxtc2-sycl/block.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
