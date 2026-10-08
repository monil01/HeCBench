# kmeans Ontology Checkpoint

Status: complete
Agent: codex-generator

## Summary

kmeans benchmark with cuda, hip, omp, sycl implementations; first-pass ontology generated from metadata and source signals.

## Evidence

* `benchmarks.yaml` - Catalogue categories, models, and test metadata when available.
* `src/kmeans-cuda/cluster.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/kmeans-cuda/getopt.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/kmeans-hip/cluster.cu` - Primary source evidence for implementation features and benchmark behavior.
* `src/kmeans-hip/getopt.cpp` - Primary source evidence for implementation features and benchmark behavior.
* `src/kmeans-omp/cluster.c` - Primary source evidence for implementation features and benchmark behavior.
* `src/kmeans-omp/getopt.c` - Primary source evidence for implementation features and benchmark behavior.
* `src/kmeans-sycl/cluster.c` - Primary source evidence for implementation features and benchmark behavior.
* `src/kmeans-sycl/getopt.c` - Primary source evidence for implementation features and benchmark behavior.

## Validation

* Source paths and controlled vocabulary are validated by generation constraints.
* Derived indexes regenerated after writing this record.

## Open Questions

* First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements.
