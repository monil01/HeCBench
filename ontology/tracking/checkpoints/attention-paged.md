# attention-paged Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

attention-paged benchmark with cuda, hip, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/attention-paged-cuda/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-paged-cuda/reference.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-paged-cuda/attention_dtypes.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-paged-hip/main.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-paged-hip/kvcache.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-paged-sycl/main.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-paged-sycl/attention_dtypes.h` - Primary source evidence for implementation features and benchmark behavior.
* `src/attention-paged-sycl/attention_generic.h` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
