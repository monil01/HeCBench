# su3 Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

su3 benchmark with cuda, hip, julia, omp, serial, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/su3-cuda/lattice.hpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/su3-cuda/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/su3-hip/lattice.hpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/su3-hip/mat_nn_cuda.hpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/su3-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/su3-omp/lattice.hpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/su3-omp/mat_nn_openmp.hpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/su3-serial/lattice.hpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/su3-serial/main` - Primary source evidence for implementation features and benchmark behavior.
* `src/su3-sycl/lattice.hpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/su3-sycl/mat_nn_sycl.hpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
