# miniWeather Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

miniWeather benchmark with cuda, hip, julia, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/miniWeather-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/miniWeather-cuda/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/miniWeather-cuda/check_output.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/miniWeather-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/miniWeather-hip/kernels.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/miniWeather-julia/main.jl` - Primary source evidence for implementation features and benchmark behavior.
* `src/miniWeather-omp/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/miniWeather-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
