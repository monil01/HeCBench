# black-scholes Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

black-scholes benchmark with cuda, hip, julia, mojo, omp, rust, serial, sycl, triton implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/black-scholes-cuda/blackScholesAnalyticEngine.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/black-scholes-cuda/blackScholesAnalyticEngineKernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/black-scholes-hip/blackScholesAnalyticEngine.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/black-scholes-hip/blackScholesAnalyticEngineKernels.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/black-scholes-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/black-scholes-mojo/main.mojo` - Primary source evidence for implementation features and benchmark behavior.
* `src/black-scholes-omp/blackScholesAnalyticEngine.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/black-scholes-omp/blackScholesAnalyticEngineKernels.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/black-scholes-serial/blackScholesAnalyticEngine.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/black-scholes-serial/blackScholesAnalyticEngineKernels.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/black-scholes-sycl/blackScholesAnalyticEngine.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
