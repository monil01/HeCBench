# srad Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

srad benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/srad-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/srad-cuda/README` - Primary source evidence for implementation features and benchmark behavior.
* `src/srad-cuda/compress_kernel.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/srad-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/srad-hip/README` - Primary source evidence for implementation features and benchmark behavior.
* `src/srad-hip/compress_kernel.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/srad-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/srad-omp/main.c` - Primary source evidence for implementation features and benchmark behavior.
* `src/srad-omp/main.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/srad-serial/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/srad-serial/main.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
