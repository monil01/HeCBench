# tridiagonal Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

tridiagonal benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/tridiagonal-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/tridiagonal-cuda/cmd_arg_reader.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/tridiagonal-cuda/cmd_arg_reader.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/tridiagonal-cuda/cpu_solvers.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/tridiagonal-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/tridiagonal-hip/cmd_arg_reader.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/tridiagonal-hip/cmd_arg_reader.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/tridiagonal-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/tridiagonal-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/tridiagonal-omp/cmd_arg_reader.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/tridiagonal-omp/cmd_arg_reader.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
