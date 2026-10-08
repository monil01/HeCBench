# xsbench Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

xsbench benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/xsbench-cuda/GridInit.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/xsbench-cuda/Main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/xsbench-hip/Simulation.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/xsbench-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/xsbench-omp/Simulation.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/xsbench-serial/Simulation.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/xsbench-sycl/Simulation.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
