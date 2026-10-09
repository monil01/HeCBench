# Embedding Similarity Relationships In The Ontology

Benchmark relationships can be represented in two complementary ways:

1. Embedded links inside each `ontology/benchmarks/<id>.yaml` record.
2. Derived graph indexes under `ontology/relationships/`.

This keeps each benchmark self-describing while still supporting graph search
and clustering without loading every YAML file.

## Embedded Record Shape

Each benchmark may include:

```yaml
relationships:
  embedded_edges:
    - target: softmax-online
      relationship_type: optimized-variant
      similarity_score: 0.84
      confidence: high
      bidirectional: true
      reasons:
        - shared-name-token
        - shared-application-domain
        - shared-computational-motif
        - variant-name-pattern
      evidence:
        shared_fields:
          - taxonomy.computational_motifs
          - parallelism.parallel_patterns
        shared_terms:
          - reduction
          - dense-array
        differing_terms:
          - online recurrence
      notes: Online softmax is an optimized streaming variant.
  cluster_membership:
    algorithm_cluster: softmax-family
    domain_cluster: deep-learning-inference
    resource_cluster: dense-reduction-memory
    implementation_cluster: broad-backend-handwritten
  nearest_neighbors:
    - softmax-online
    - softmax-fused
```

Embed only the most useful top neighbors or curated relationships in each
benchmark record. Store exhaustive pairwise edges in derived relationship
indexes.

## Relationship Indexes

Recommended files:

```text
ontology/relationships/
  similarity_edges.jsonl
  by-relationship-type.yaml
  clusters.yaml
  method.md
```

Each JSONL edge should be explainable:

```json
{"source":"softmax","target":"softmax-online","relationship_type":"optimized-variant","similarity_score":0.84,"reasons":["shared-name-token","shared-computational-motif","variant-name-pattern"]}
```

## Why This Extends The Current Ontology Cleanly

The current ontology already has enough fields for a similarity function:

* algorithm families
* scientific and application domains
* problem classes
* computational motifs
* workload shape and access regularity
* resource bias and limiting factors
* parallel patterns
* language and backend features
* data layout and precision model
* validation style
* backend availability

Relationship edges should therefore be generated from existing ontology fields,
not from source code directly, except when manually curating a relationship.

## Initial Scoring Method

Use weighted Jaccard similarity over ontology fields:

```text
0.18 algorithm_families
0.14 scientific_domains + application_domains
0.14 problem_classes
0.14 computational_motifs
0.10 workload_shape + access_regularity
0.10 resource_bias + limiting_factors
0.08 parallel_patterns
0.08 language_features + programming_models
0.07 data_layout + precision_model
0.05 validation + validation_strength
0.02 available_backends
```

Add small boosts for obvious benchmark variants:

* shared normalized name root: `+0.10`
* variant suffix such as `fused`, `online`, `batched`, `2d`, `3d`, `ex`, or
  `v2`: `+0.08`
* strong validation compatibility: `+0.05`

Keep all derived edges above `0.45`. Embed only top 5 to 10 neighbors in each
benchmark record.

