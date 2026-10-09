# Ontology Category Gap Analysis

Snapshot date: 2026-10-09

Records analyzed: 538

## Current Distribution

The completed ontology is useful for broad search, but the current labels show
two concentration points:

```text
scientific_domains
statistics              302
computational-physics    42
machine-learning         39
linear-algebra           36
systems                  24
bioinformatics           22
graph-analytics          21
image-processing         18
cryptography             15
```

```text
resource_bias
mixed                  406
synchronization-bound   90
compute-bound           18
memory-bound            17
latency-bound            7
```

This means many generated records are searchable, but not yet differentiated
enough for common benchmark-selection questions such as:

* Which benchmarks are irregular memory workloads?
* Which are launch-overhead or transfer dominated?
* Which are deterministic enough for strict cross-backend correctness tests?
* Which records need manual review because the domain was inferred from a
  vague name?
* Which benchmarks are portable across many backends versus single-backend
  probes?

## Recommended New Axes

The useful additions are orthogonal axes, not just more domain labels.

1. `application_domain`

`scientific_domains` should stay broad. `application_domain` can capture
actionable groups such as `deep-learning-inference`, `sparse-linear-algebra`,
`runtime-systems`, `genomics-sequence`, `database-indexing`,
`security-crypto`, and `benchmark-probe`.

2. `problem_class`

This captures the algorithmic task shape: `normalization`,
`attention-mechanism`, `sorting-selection`, `prefix-operation`,
`memory-transfer`, `synchronization-probe`, `finite-difference`, and similar.
It helps split the 410 `numerical-kernel` records into more meaningful groups.

3. `workload_shape`

This captures execution structure: `elementwise`, `row-wise`, `batched`,
`iterative-solver`, `multi-stage-pipeline`, `irregular-frontier`, and
`microbenchmark-loop`.

4. `access_regularity`

This is important for hardware studies. It separates `regular-contiguous`,
`regular-strided`, `tiled-local`, `indirect-indexed`, `random-access`,
`pointer-chasing`, and `sparse-structured`.

5. `determinism` and `validation_strength`

Validation currently says whether a reference or self-check exists. The new
axis records how strong that evidence is and whether random or atomic behavior
can affect reproducibility.

6. `limiting_factor`

`resource_bias` is intentionally coarse. `limiting_factor` allows searchable
subcategories such as `global-memory-bandwidth`, `atomic-contention`,
`launch-overhead`, `host-device-transfer`, `occupancy`, and
`branch-divergence`.

7. `device_interaction`

This records runtime behavior missing from `kernel_count`: repeated launches,
host-device round trips, library dispatch, concurrent streams, graph capture,
and multi-device execution.

8. `portability_level` and `backend_equivalence`

These help users find benchmarks that are broadly portable or identify cases
where backend implementations are not comparable, such as library-wrapper
versus handwritten kernels.

9. `evidence_strength` and `review_priority`

These are workflow categories. They make it easy to query records needing
human cleanup: broad domain fallback, mixed resource bias, missing validation,
high kernel count, library wrapper, external data, abbreviated names, or
cross-backend mismatch.

## Files Updated

The new optional axes were added to:

* `ontology/schema/benchmark-ontology.schema.yaml`
* `ontology/schema/controlled-vocabulary.yaml`
* `agent_instrcution_codex_taxonomy.md`

Existing records remain valid because these fields are optional refinement
fields for the next pass.

