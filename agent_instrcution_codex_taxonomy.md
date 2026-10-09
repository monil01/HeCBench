# HeCBench Benchmark Taxonomy and Ontology - Agent Instructions (Codex)

This run-book is for Codex agents creating a searchable ontology for the
HeCBench benchmark catalogue. The source tree is `src/`; the ontology tree
must be a sibling directory named `ontology/`.

The goal is not to summarize benchmarks casually. The goal is to produce
consistent, evidence-backed metadata so benchmarks can be searched, grouped,
filtered, and reused by algorithm family, scientific domain, implementation
language, accelerator model, language feature, memory behavior, parallel
pattern, kernel structure, validation method, and workload shape.

## 1. Scope

Generate one ontology record per logical benchmark, not one record per backend
directory. A logical benchmark is the base name before the final backend
suffix:

* `src/adam-cuda/`, `src/adam-hip/`, `src/adam-omp/`, and `src/adam-sycl/`
  all contribute to `ontology/benchmarks/adam.yaml`.
* A backend suffix is one of `cuda`, `hip`, `omp`, `sycl`, `julia`, `rust`,
  `mojo`, `triton`, or `serial`.
* If a directory name contains hyphens inside the benchmark name, preserve
  them. Example: `aligned-types-cuda` maps to benchmark `aligned-types`.

Do not modify `src/` while performing taxonomy work. Treat source files,
`benchmarks.yaml`, `README.md`, and build files as evidence only.

## 2. Required Output Layout

Create and maintain this directory structure:

```text
ontology/
  README.md
  schema/
    benchmark-ontology.schema.yaml
    controlled-vocabulary.yaml
  benchmarks/
    <benchmark>.yaml
  indexes/
    benchmarks.jsonl
    by-category.yaml
    by-backend.yaml
    by-language.yaml
    by-pattern.yaml
    by-resource-bias.yaml
    by-kernel-structure.yaml
  relationships/
    similarity_edges.jsonl
    by-relationship-type.yaml
    clusters.yaml
    method.md
  tracking/
    worklist.yaml
    status.jsonl
    completed.log
    deferred.yaml
    agents/
      <agent-id>.md
    checkpoints/
      <benchmark>.md
```

`ontology/benchmarks/<benchmark>.yaml` is the source of truth for each
benchmark ontology record. Files under `ontology/indexes/` are derived search
indexes and may be regenerated from the benchmark records. Files under
`ontology/relationships/` are derived graph indexes and relationship
methodology. Benchmark records may also embed selected links directly under
their own `relationships` field. Files under `ontology/tracking/` are
operational state for restart, delegation, and audit.

## 3. Evidence Rules

Every non-obvious classification must be grounded in evidence.

Use these sources in this order:

1. `benchmarks.yaml` for catalogue name, categories, available models, test
   arguments, expected output regex, and timeout.
2. `src/<benchmark>-*/` file names, extensions, build files, and source code
   for programming model, language, kernels, data structures, dependencies,
   validation logic, and runtime behavior.
3. Repository documentation such as `README.md`, benchmark-local `README`,
   comments, licenses, or copied upstream notes.
4. Conservative inference from well-known algorithm names only when direct
   evidence is missing. Mark these as `confidence: inferred`.

Do not invent missing facts. Use `unknown` or an empty list when evidence is
insufficient. Prefer a precise `notes` entry over a confident-looking guess.

## 4. Per-Benchmark Ontology Schema

Each `ontology/benchmarks/<benchmark>.yaml` file must use this structure:

```yaml
id: adam
name: adam
display_name: Adam optimizer
summary: Updates parameters with first and second moment estimates.

source:
  benchmark_dirs:
    - src/adam-cuda
    - src/adam-hip
    - src/adam-omp
    - src/adam-sycl
  metadata_file: benchmarks.yaml
  primary_evidence:
    - path: src/adam-cuda/main.cu
      reason: kernel implementation and data movement
    - path: benchmarks.yaml
      reason: category, models, and test metadata

catalogue:
  benchmark_group: adam
  available_backends: [cuda, hip, omp, sycl]
  implementation_languages: [cuda-cpp, hip-cpp, cxx-openmp, sycl-cpp]
  benchmark_suite_category: [ml]
  test:
    args: ["10000", "200", "100"]
    regex: "(?:Average kernel execution time )([0-9.+-e]+)(?: \\(ms\\))"
    timeout_seconds: 300

taxonomy:
  benchmark_type:
    - numerical-kernel
    - optimizer
  scientific_domains:
    - machine-learning
  algorithm_families:
    - stochastic-optimization
  computational_motifs:
    - dense-array
    - elementwise-map
    - reduction
  data_structures:
    - dense-vector
  input_data:
    shape: vector
    synthetic_or_real: synthetic
    precision: [float32]
  output_data:
    shape: vector
    validation: self-check

parallelism:
  kernel_count: 1
  multi_kernel: false
  kernel_names:
    - adam_kernel
  parallel_patterns:
    - data-parallel-map
  synchronization:
    - none
  atomics: false
  reductions: false
  memory_access_patterns:
    - contiguous
    - coalesced
  locality:
    temporal: low
    spatial: high

resource_model:
  resource_bias: memory-bound
  arithmetic_intensity: low
  working_set: O(n)
  branch_divergence: low
  communication_intensity: low
  confidence: inferred

language_features:
  cuda:
    - global-kernel
    - device-memory
    - grid-stride-or-indexed-threading
    - explicit-host-device-copy
    - launch-configuration
  hip:
    - global-kernel
    - device-memory
  omp:
    - parallel-for
    - target-offload
    - reduction-clause
  sycl:
    - queue-submit
    - parallel_for
    - buffer-accessor
  cxx:
    - templates
    - std-vector
    - pointer-arithmetic
  code_structure:
    - single-translation-unit
    - separate-kernel-header
    - handwritten-kernel
  memory_model:
    - explicit-device-allocation
    - explicit-copy
    - contiguous-array

dependencies:
  libraries: []
  external_data: []
  generated_files: []

search:
  keywords:
    - adam
    - optimizer
    - machine-learning
    - dense-vector
    - elementwise
  aliases:
    - adam optimizer
  related_benchmarks:
    - adamw
    - sgd

relationships:
  embedded_edges:
    - target: adamw
      relationship_type: same-benchmark-family
      similarity_score: 0.82
      confidence: high
      bidirectional: true
      reasons:
        - shared-name-token
        - shared-application-domain
        - shared-problem-class
        - shared-computational-motif
      evidence:
        shared_fields:
          - taxonomy.scientific_domains
          - taxonomy.computational_motifs
          - catalogue.available_backends
        shared_terms:
          - machine-learning
          - dense-array
          - reduction
        differing_terms:
          - adamw uses decoupled weight decay
      notes: Closely related optimizer update benchmark.
  cluster_membership:
    algorithm_cluster: optimizer-update
    domain_cluster: deep-learning-training
    resource_cluster: dense-memory-low-ai
    implementation_cluster: broad-backend-handwritten
  nearest_neighbors:
    - adamw
    - gd
    - mlp

quality:
  completeness: partial
  confidence: medium
  reviewed_by: codex
  last_updated: "2026-10-07"
  open_questions:
    - Confirm whether all backends use the same numerical precision.
```

Keep field names stable. Add new fields only by updating
`ontology/schema/benchmark-ontology.schema.yaml` and documenting the reason.

## 5. Controlled Vocabulary

Use lowercase kebab-case values. Prefer existing terms in
`ontology/schema/controlled-vocabulary.yaml`. If a new term is needed, add it
there first with a one-line definition.

Minimum vocabularies to maintain:

* `benchmark_type`: `numerical-kernel`, `mini-app`, `solver`, `stencil`,
  `linear-algebra`, `graph-algorithm`, `sorting`, `search`, `cryptography`,
  `compression`, `image-processing`, `signal-processing`, `machine-learning`,
  `physics-simulation`, `finance`, `random-number-generation`, `microbenchmark`.
* `scientific_domains`: `machine-learning`, `computational-fluid-dynamics`,
  `molecular-dynamics`, `computational-physics`, `bioinformatics`,
  `cryptography`, `computer-vision`, `image-processing`, `linear-algebra`,
  `graph-analytics`, `statistics`, `optimization`, `geospatial`,
  `computational-finance`, `systems`.
* `application_domain`: `deep-learning-training`, `deep-learning-inference`,
  `sparse-linear-algebra`, `dense-linear-algebra`, `graph-processing`,
  `image-filtering`, `image-geometry`, `signal-transform`,
  `physical-simulation`, `molecular-simulation`, `weather-climate`,
  `computational-finance`, `genomics-sequence`, `database-indexing`,
  `runtime-systems`, `data-compression`, `security-crypto`,
  `optimization-search`, `benchmark-probe`, `unknown`.
* `problem_class`: `classification-metric`, `optimization-update`,
  `normalization`, `activation-function`, `attention-mechanism`,
  `matrix-factorization`, `sparse-solve`, `nearest-neighbor`,
  `traversal-connectivity`, `finite-difference`, `particle-interaction`,
  `random-sampling`, `sorting-selection`, `prefix-operation`,
  `string-byte-processing`, `memory-transfer`, `synchronization-probe`,
  `geometric-transform`, `unknown`.
* `computational_motifs`: `dense-array`, `sparse-array`, `stencil`,
  `reduction`, `scan`, `sort`, `histogram`, `scatter`, `gather`,
  `map`, `elementwise-map`, `matrix-multiply`, `convolution`, `graph-traversal`,
  `dynamic-programming`, `monte-carlo`, `particle-method`, `fft`,
  `random-access`, `pointer-chasing`, `atomic-update`.
* `parallel_patterns`: `data-parallel-map`, `blocked-tile`, `thread-per-element`,
  `thread-per-row`, `warp-level`, `shared-memory-tile`, `parallel-reduction`,
  `parallel-scan`, `producer-consumer`, `task-parallel`, `pipeline`,
  `multi-stage-kernel`.
* `resource_bias`: `compute-bound`, `memory-bound`, `bandwidth-bound`,
  `latency-bound`, `synchronization-bound`, `branch-bound`, `io-bound`,
  `mixed`, `unknown`.
* `kernel_structure`: `single-kernel`, `multi-kernel`, `library-call`,
  `host-only`, `hybrid-host-device`, `pipeline`.
* `validation`: `self-check`, `checksum`, `golden-output`, `reference-cpu`,
  `regex-only`, `none-found`.
* `validation_strength`: `strong-reference`, `self-consistency`,
  `smoke-test`, `timing-only`, `none-found`, `unknown`.
* `workload_shape`: `elementwise`, `row-wise`, `column-wise`, `tiled-2d`,
  `tiled-3d`, `batched`, `streaming`, `iterative-solver`,
  `multi-stage-pipeline`, `irregular-frontier`, `library-call-wrapper`,
  `microbenchmark-loop`, `unknown`.
* `access_regularity`: `regular-contiguous`, `regular-strided`, `tiled-local`,
  `indirect-indexed`, `random-access`, `pointer-chasing`,
  `sparse-structured`, `data-dependent`, `unknown`.
* `control_flow`: `branchless`, `simple-branching`, `divergent-branching`,
  `loop-bound-variable`, `recursive-or-queue`, `state-machine`, `unknown`.
* `determinism`: `deterministic`, `deterministic-with-tolerance`,
  `nondeterministic-atomics`, `stochastic-seeded`, `stochastic-unseeded`,
  `unknown`.
* `statefulness`: `stateless-kernel`, `accumulative`, `iterative-state`,
  `persistent-state`, `streaming-state`, `unknown`.
* `data_reuse`: `none-or-low`, `cache-reuse`, `shared-memory-reuse`,
  `register-reuse`, `temporal-blocking`, `producer-consumer-reuse`, `unknown`.
* `limiting_factor`: `global-memory-bandwidth`, `memory-latency`,
  `arithmetic-throughput`, `tensor-core-throughput`, `atomic-contention`,
  `synchronization-overhead`, `branch-divergence`, `occupancy`,
  `launch-overhead`, `host-device-transfer`, `io-filesystem`, `unknown`.
* `device_interaction`: `host-only`, `single-kernel-launch`,
  `repeated-kernel-launch`, `multi-kernel-sequence`, `concurrent-streams`,
  `graph-capture`, `host-device-roundtrip`, `library-dispatch`,
  `multi-device`, `unknown`.
* `portability_level`: `single-backend`, `few-backends`, `broad-backend`,
  `cross-language`, `unknown`.
* `backend_equivalence`: `same-algorithm`, `same-interface-different-algorithm`,
  `backend-specific-optimized`, `library-vs-handwritten`,
  `incomplete-port-set`, `unknown`.
* `evidence_strength`: `source-inspected`, `metadata-only`, `name-inferred`,
  `generated-first-pass`, `manually-reviewed`.
* `review_priority`: `domain-fallback`, `resource-mixed`,
  `missing-validation`, `high-kernel-count`, `library-wrapper`,
  `external-data`, `abbreviated-name`, `cross-backend-mismatch`,
  `performance-sensitive`.
* `relationship_type`: `same-benchmark-family`, `variant-of`,
  `optimized-variant`, `dimensional-variant`, `precision-variant`,
  `same-algorithm-family`, `same-application-domain`, `same-problem-class`,
  `same-computational-motif`, `same-resource-profile`,
  `same-memory-access-pattern`, `same-parallel-pattern`,
  `same-language-feature`, `cross-backend-port`, `validation-compatible`,
  `library-alternative`, `pipeline-stage-related`, `weakly-related`.
* `similarity_reason`: `shared-name-token`, `shared-algorithm-family`,
  `shared-scientific-domain`, `shared-application-domain`,
  `shared-problem-class`, `shared-computational-motif`,
  `shared-resource-bias`, `shared-limiting-factor`,
  `shared-workload-shape`, `shared-access-regularity`,
  `shared-data-layout`, `shared-precision-model`, `shared-parallel-pattern`,
  `shared-language-feature`, `shared-backend-set`, `shared-validation-style`,
  `variant-name-pattern`, `manual-link`, `inferred-low-confidence`.
* `programming_model`: `cuda`, `hip`, `openmp-host`, `openmp-target`, `sycl`,
  `julia`, `julia-cuda`, `rust`, `mojo`, `triton`, `serial-c`, `serial-cpp`,
  `vendor-library`.
* `memory_model`: `host-only-memory`, `explicit-device-allocation`,
  `explicit-copy`, `unified-memory`, `managed-memory`, `sycl-buffer-accessor`,
  `sycl-usm`, `stack-allocation`, `heap-allocation`, `contiguous-array`,
  `strided-array`, `struct-of-arrays`, `array-of-structs`, `shared-local-memory`,
  `constant-memory`, `texture-memory`, `pinned-memory`.
* `code_structure`: `single-translation-unit`, `multi-file`, `header-only-kernel`,
  `separate-kernel-header`, `templated-kernel`, `macro-generated-code`,
  `generated-code`, `handwritten-kernel`, `library-wrapper`, `object-oriented`,
  `procedural`, `functional-style`, `unsafe-code`, `inline-assembly`.
* `language_feature_terms`: `global-kernel`, `device-function`, `host-device-function`,
  `launch-configuration`, `grid-stride-loop`, `thread-indexing`, `block-indexing`,
  `shared-memory`, `local-memory`, `warp-shuffle`, `subgroup-operation`,
  `barrier`, `atomic-operation`, `reduction-clause`, `simd-pragma`,
  `parallel-for`, `target-offload`, `teams-distribute`, `collapse-clause`,
  `queue-submit`, `parallel_for`, `nd-range`, `buffer-accessor`, `usm-malloc`,
  `event-dependency`, `triton-jit`, `program-id`, `masking`, `constexpr`,
  `templates`, `lambda`, `macro`, `pointer-arithmetic`, `raw-pointer`,
  `cuda-global-kernel`, `cuda-device-function`, `cuda-host-device-function`,
  `cuda-launch-bounds`, `cuda-dynamic-shared-memory`, `cuda-static-shared-memory`,
  `cuda-constant-memory`, `cuda-texture-memory`, `cuda-surface-memory`,
  `cuda-managed-memory`, `cuda-pinned-memory`, `cuda-stream`, `cuda-event`,
  `cuda-graph`, `cuda-cooperative-groups`, `cuda-dynamic-parallelism`,
  `cuda-warp-primitive`, `cuda-tensor-core`, `cuda-wmma`, `cuda-mma`,
  `cuda-async-copy`, `cuda-prefetch`, `cuda-thrust`, `cuda-cub`,
  `cuda-curand`, `cuda-cublas`, `cuda-cusparse`, `cuda-cufft`, `cuda-cudnn`,
  `std-vector`, `span-or-view`, `iterator`, `slice`, `broadcasting`,
  `multiple-dispatch`, `parametric-dispatch`, `type-stable-kernel`,
  `abstract-type-dispatch`, `concrete-array-type`, `views`, `subarray-view`,
  `array-comprehension`, `generator-expression`, `dot-fusion`, `in-place-bang-function`,
  `preallocation`, `allocation-heavy`, `global-constant`, `function-barrier`,
  `bounds-check-elision`, `fastmath-macro`, `simd-macro`, `threads-macro`,
  `distributed-computing`, `cuda-array`, `cuda-kernel`, `cuda-broadcast`,
  `cuda-device-function`, `kernel-abstractions`, `gpu-array-interface`,
  `adapt-struct`, `static-arrays`, `linearalgebra-blas`, `sparsearrays`,
  `random-stdlib`, `unsafe-block`, `rayon-parallelism`, `simd-intrinsics`,
  `ffi-call`, `vendor-blas`, `vendor-sparse`, `vendor-random`.

## 6. Classification Guidance

Classify from behavior, not from names alone.

* `compute-bound`: many arithmetic operations per loaded value, expensive math
  functions, dense matrix multiply, transcendental-heavy kernels, crypto rounds.
* `memory-bound`: simple arithmetic over large arrays, copy/transpose, gather,
  scatter, sparse matrix-vector operations, stencil with low reuse.
* `latency-bound`: pointer chasing, graph traversal, random access, irregular
  sparse structures.
* `synchronization-bound`: heavy atomics, locks, barriers, or repeated global
  reductions.
* `multi_kernel: true`: the benchmark launches multiple named kernels or uses
  multiple major compute stages, even if wrapped in one executable.
* `kernel_count`: count major compute kernels/stages, not helper functions.
  Use `unknown` if the source is too complex to count confidently.
* `programming_model`: classify the execution model, not just the file
  extension. C++ code using OpenMP target offload is `openmp-target`; C++ code
  using only CPU threads is `openmp-host`; a CUDA file that only calls cuBLAS
  should include `cuda` and `vendor-library`.
* `implementation_languages`: record source language plus accelerator dialect:
  `c`, `cxx`, `cuda-cpp`, `hip-cpp`, `sycl-cpp`, `openmp-c`, `openmp-cpp`,
  `julia`, `julia-cuda`, `rust`, `mojo`, `triton-python`, `python`.
* `language_features`: record features actually used, grouped by backend or
  language key. Do not list features that are merely available in that
  language. Prefer specific terms from `language_feature_terms`.
* CUDA feature examples should capture kernel shape, memory hierarchy,
  runtime behavior, and library delegation. Use generic accelerator terms
  such as `global-kernel`, `device-function`, `host-device-function`,
  `launch-configuration`, `grid-stride-loop`, `thread-indexing`,
  `block-indexing`, `barrier`, and `atomic-operation`, plus CUDA-specific
  tags when the source uses CUDA APIs or CUDA-only behavior.
* CUDA kernel declaration and launch tags: `cuda-global-kernel`,
  `cuda-device-function`, `cuda-host-device-function`, `cuda-launch-bounds`,
  `launch-configuration`, `grid-stride-loop`, `thread-indexing`,
  `block-indexing`, `templated-kernel`, `macro-generated-code`.
* CUDA memory hierarchy tags: `explicit-device-allocation`,
  `explicit-host-device-copy`, `cuda-managed-memory`, `cuda-pinned-memory`,
  `cuda-static-shared-memory`, `cuda-dynamic-shared-memory`,
  `cuda-constant-memory`, `cuda-texture-memory`, `cuda-surface-memory`,
  `register-pressure-sensitive`, `local-memory-spill-risk`.
* CUDA synchronization and warp-level tags: `barrier`, `atomic-operation`,
  `warp-shuffle`, `cuda-warp-primitive`, `cuda-cooperative-groups`,
  `block-level-reduction`, `warp-level-reduction`, `grid-level-reduction`.
* CUDA runtime and orchestration tags: `cuda-stream`, `cuda-event`,
  `cuda-graph`, `cuda-prefetch`, `cuda-peer-access`, `cuda-memset`,
  `cuda-occupancy-api`, `cuda-error-checking`, `cuda-timer-event`,
  `cuda-dynamic-parallelism`, `cuda-cooperative-launch`.
* CUDA math and special hardware tags: `cuda-tensor-core`, `cuda-wmma`,
  `cuda-mma`, `cuda-async-copy`, `fast-math`, `intrinsic-math`,
  `half-precision`, `bfloat16`, `fp8`, `mixed-precision`.
* CUDA library and framework tags: `cuda-cublas`, `cuda-cusparse`,
  `cuda-cufft`, `cuda-curand`, `cuda-cudnn`, `cuda-thrust`, `cuda-cub`,
  `cuda-nvrtc`, `cuda-driver-api`. Add `vendor-library` to
  `programming_model` when the benchmark's main computation is delegated to
  one of these libraries.
* For CUDA ontology records, distinguish handwritten kernels from library
  wrappers. Use `handwritten-kernel` when the benchmark defines important
  `__global__` kernels; use `library-wrapper` and the matching library tag
  when most timed work is done by cuBLAS, cuSPARSE, cuFFT, cuDNN, CUB, Thrust,
  or another library.
* For CUDA memory classification, distinguish allocation/copy model from
  access pattern. `cudaMalloc` plus `cudaMemcpy` implies
  `explicit-device-allocation` and `explicit-host-device-copy`; `cudaMallocManaged`
  implies `cuda-managed-memory`; `cudaHostAlloc` or registered host memory
  implies `cuda-pinned-memory`; use `cuda-prefetch` only when explicit managed
  memory prefetch calls appear.
* For CUDA concurrency classification, use `cuda-stream` only when the source
  creates or uses non-default streams. Use `cuda-event` for synchronization or
  timing events. Use `cuda-graph` only when graph capture, graph creation, or
  graph launch APIs are present.
* HIP feature examples: `global-kernel`, `device-function`,
  `host-device-function`, `launch-configuration`, `grid-stride-loop`,
  `thread-indexing`, `block-indexing`, `shared-memory`, `constant-memory`,
  `warp-shuffle`, `atomic-operation`, `stream`, `event`,
  `explicit-device-allocation`, `explicit-host-device-copy`, `managed-memory`,
  `pinned-memory`, `rocBLAS`, `rocSPARSE`.
* OpenMP feature examples: `parallel-for`, `simd-pragma`, `collapse-clause`,
  `reduction-clause`, `schedule-static`, `schedule-dynamic`, `atomic`,
  `critical`, `barrier`, `task`, `target-offload`, `teams-distribute`,
  `map-clause`, `declare-target`.
* SYCL feature examples: `queue-submit`, `handler`, `parallel_for`, `single_task`,
  `nd-range`, `sub_group`, `buffer-accessor`, `local-accessor`, `usm-malloc`,
  `event-dependency`, `in-order-queue`, `reduction`, `atomic-ref`.
* Triton feature examples: `triton-jit`, `program-id`, `block-pointer`,
  `masking`, `tl-load-store`, `tl-dot`, `constexpr-meta-parameter`,
  `autotune`, `num-warps`, `num-stages`.
* Julia feature examples should be more detailed than just `julia`. Record
  dispatch and specialization behavior with `multiple-dispatch`,
  `parametric-dispatch`, `type-stable-kernel`, `abstract-type-dispatch`,
  `function-barrier`, and `concrete-array-type`. Record array semantics with
  `broadcasting`, `dot-fusion`, `views`, `subarray-view`,
  `array-comprehension`, `generator-expression`, `in-place-bang-function`,
  `preallocation`, and `allocation-heavy`. Record compiler and loop controls
  with `bounds-check-elision`, `fastmath-macro`, `simd-macro`,
  `inbounds-macro`, `generated-function`, and `macro`. Record CPU parallelism
  with `threads-macro`, `threadid-indexing`, `atomic-operation`, and
  `distributed-computing`. Record GPU use with `cuda-array`, `cuda-kernel`,
  `cuda-broadcast`, `cuda-device-function`, `kernel-abstractions`,
  `gpu-array-interface`, and `adapt-struct`. Record common package-backed
  functionality with `linearalgebra-blas`, `sparsearrays`, `random-stdlib`,
  `static-arrays`, `fft-library`, and `statistics-stdlib`.
* For Julia ontology records, distinguish `broadcasting` from `dot-fusion`.
  Use `broadcasting` when dotted operations are present, and add `dot-fusion`
  when chained dotted operations are intentionally fused into one loop or GPU
  broadcast kernel.
* For Julia GPU records, distinguish high-level GPU array operations from
  handwritten kernels. Use `cuda-array` or `gpu-array-interface` for CuArray
  style code, `cuda-broadcast` for dotted GPU array operations, and
  `cuda-kernel` only when the code defines or launches an explicit kernel.
* For Julia performance classification, note allocation behavior. Use
  `preallocation` when buffers are reused or passed into bang functions; use
  `allocation-heavy` when the main timed path repeatedly creates arrays,
  comprehensions, temporary views that allocate, or converted copies.
* Rust feature examples: `ownership-borrowing`, `slice`, `iterator`,
  `unsafe-block`, `rayon-parallelism`, `simd-intrinsics`, `generic-function`,
  `trait-bound`, `ffi-call`, `no-std`.
* Mojo feature examples: `fn`, `struct`, `parameterized-function`,
  `simd-vector`, `unsafe-pointer`, `parallelize`, `value-semantics`.
* C/C++ feature examples: `raw-pointer`, `pointer-arithmetic`,
  `manual-allocation`, `std-vector`, `span-or-view`, `templates`, `constexpr`,
  `lambda`, `macro`, `restrict-pointer`, `simd-intrinsics`, `openmp-pragma`,
  `vendor-library-call`.
* `memory_model`: capture allocation and data movement separately from
  algorithmic access pattern. Examples include `host-only-memory`,
  `explicit-device-allocation`, `explicit-copy`, `unified-memory`,
  `sycl-buffer-accessor`, `sycl-usm`, `stack-allocation`, `heap-allocation`,
  `shared-local-memory`, `constant-memory`, `texture-memory`, and
  `pinned-memory`.
* `data_layout`: classify physical layout when visible: `contiguous-array`,
  `strided-array`, `pitched-allocation`, `array-of-structs`,
  `struct-of-arrays`, `csr`, `csc`, `coo`, `ellpack`, `blocked-tile`,
  `interleaved`, `packed-bits`.
* `code_structure`: classify how the implementation is organized:
  `single-translation-unit`, `multi-file`, `header-only-kernel`,
  `separate-kernel-header`, `templated-kernel`, `macro-generated-code`,
  `generated-code`, `handwritten-kernel`, `library-wrapper`, `object-oriented`,
  `procedural`, `functional-style`, `unsafe-code`, `inline-assembly`.
* `dependency_kind`: distinguish `standard-library`, `vendor-runtime`,
  `vendor-math-library`, `third-party-header-only`, `third-party-compiled`,
  `generated-input`, and `external-dataset`.
* `precision_model`: record numeric types used in main data paths, such as
  `int32`, `int64`, `float16`, `bfloat16`, `float32`, `float64`, `complex64`,
  `complex128`, `mixed-precision`, `fixed-point`, `quantized-int8`,
  `fp8`, `mxfp8`, or `unknown`.
* `application_domain` and `problem_class`: use these to avoid overloading
  `scientific_domains`. For example, `statistics` may be too broad for a
  generated first-pass record, while `problem_class: sorting-selection` or
  `application_domain: runtime-systems` gives search a more actionable axis.
* `workload_shape`: classify how work is organized independently of scientific
  domain. A benchmark may be `deep-learning-inference` and also
  `workload_shape: batched`; another may be `systems` and
  `workload_shape: microbenchmark-loop`.
* `access_regularity`: record whether memory references are predictable. This
  separates regular dense kernels from sparse, indexed, random-access, and
  pointer-chasing workloads even when all are currently labeled `dense-array`
  or `map`.
* `determinism`: distinguish seeded stochastic workloads from deterministic
  kernels and atomic-order-sensitive reductions. This is important when using
  benchmark outputs for cross-backend correctness testing.
* `limiting_factor`: use this as a more specific companion to `resource_bias`.
  `resource_bias: mixed` can still have likely limiting factors such as
  `launch-overhead`, `host-device-transfer`, `atomic-contention`, or
  `occupancy`.
* `device_interaction`: record runtime behavior that is not visible from
  kernel count alone: repeated launches, host-device round trips, library
  dispatch, multi-device behavior, or graph/stream orchestration.
* `portability_level` and `backend_equivalence`: use these to group benchmarks
  by how reusable they are across languages/backends, and to flag cases where
  one backend is a library wrapper while another is handwritten.
* `review_priority`: mark records that need human refinement. The first full
  ontology pass produced many broad `statistics` and `mixed` labels; use
  `domain-fallback` and `resource-mixed` to queue targeted cleanup.
* `relationships.embedded_edges`: store only the most useful explainable
  relationships directly in benchmark records, typically top 5 to 10
  neighbors or manually curated links. Keep exhaustive pairwise graph data in
  `ontology/relationships/similarity_edges.jsonl`.
* `relationship_type`: choose the strongest true relationship. For example,
  `softmax-online` to `softmax` should be `optimized-variant`, while `heat2d`
  to `heat` should be `dimensional-variant` if dimensionality is the main
  difference.
* `similarity_score`: use a stable 0.0 to 1.0 score. Scores above 0.75 should
  mean highly related; 0.50 to 0.75 means useful for search; below 0.50 should
  usually stay only in derived graph files unless manually important.
* `similarity_reason`: record why the edge exists. Avoid opaque scores without
  reasons; graph search should be explainable.
* `cluster_membership`: use stable, human-readable cluster ids. Clusters can be
  manually curated or generated from connected components/community detection,
  but they must be reproducible from `ontology/relationships/method.md`.

## 7. Workflow

Work in small batches and keep the ontology internally consistent.

1. Build the logical benchmark list from `src/*-*` and `benchmarks.yaml`.
2. For each benchmark, collect all implementation directories and metadata.
3. Read the smallest sufficient set of source files to classify the benchmark.
4. Write `ontology/benchmarks/<benchmark>.yaml`.
5. Regenerate derived indexes under `ontology/indexes/`.
6. Run consistency checks:
   * every ontology `id` matches its file name;
   * every listed source path exists;
   * every controlled vocabulary term is defined;
   * every backend in `benchmarks.yaml` is reflected in `available_backends`;
   * indexes contain the same benchmark count as `ontology/benchmarks/*.yaml`.
7. Record uncertain classifications in `quality.open_questions`.

Do not block the whole taxonomy because one benchmark is hard to classify.
Write a partial ontology with `quality.completeness: partial` and continue.

### 7.1 Restart-safe tracking

Before classifying benchmarks, create tracking files under `ontology/tracking/`.
These files are part of the taxonomy work and should be committed as they
change.

Required tracking files:

* `ontology/tracking/worklist.yaml`: canonical queue of logical benchmark ids,
  discovered source directories, assigned agent if any, and status.
* `ontology/tracking/status.jsonl`: append-only event log. Write one JSON line
  for every claim, start, checkpoint, completion, deferral, validation failure,
  and commit.
* `ontology/tracking/completed.log`: one benchmark id per line after its
  ontology file, indexes, and tracking update have been committed.
* `ontology/tracking/deferred.yaml`: benchmarks skipped or left partial, with
  a concrete reason and next action.
* `ontology/tracking/agents/<agent-id>.md`: subagent assignment, owned
  benchmarks, files it may edit, start time, and current status.
* `ontology/tracking/checkpoints/<benchmark>.md`: restart checkpoint for the
  current benchmark, including evidence read, classification decisions,
  commands run, validation status, open questions, and next step.

Use these statuses in `worklist.yaml`: `pending`, `claimed`, `in_progress`,
`partial`, `deferred`, `complete`, `committed`.

Append status events in this shape:

```json
{"time":"2026-10-07T18:30:00-04:00","agent":"codex-main","benchmark":"adam","event":"claimed","status":"claimed","notes":"Assigned to local agent"}
```

Tracking rules:

* A benchmark must be claimed before editing its ontology record.
* Write or update `checkpoints/<benchmark>.md` before reading large source
  files, after writing the ontology record, after validation, and before any
  handoff or pause.
* If an agent fails, restart from `worklist.yaml`, `status.jsonl`, and the
  benchmark checkpoint. Do not rely on chat history.
* If a benchmark is already `committed`, do not redo it unless the user asks
  for reclassification or the schema changed in a way that requires migration.
* If a benchmark has `claimed` or `in_progress` status but no status event has
  been appended recently, inspect its checkpoint before taking ownership.

### 7.2 Parallel subagent workflow

Use subagents to make ontology generation faster when the user asks for
parallel work or when the benchmark list is large enough that parallelism is
clearly useful. The coordinator remains responsible for the final repository
state, schema consistency, index regeneration, and commits.

Coordinator rules:

* Split the worklist into small disjoint batches, usually 5 to 20 logical
  benchmarks per subagent depending on source complexity.
* Assign each subagent exclusive ownership of specific
  `ontology/benchmarks/<benchmark>.yaml` files and matching
  `ontology/tracking/checkpoints/<benchmark>.md` files.
* Tell every subagent it is not alone in the codebase. It must not revert or
  overwrite files outside its assigned benchmark records and checkpoints.
* Keep `ontology/schema/*` and `ontology/indexes/*` owned by the coordinator
  unless explicitly assigning a separate index-generation task.
* Record each assignment in `ontology/tracking/agents/<agent-id>.md` and append
  `assigned` events to `status.jsonl`.
* Prefer assigning related benchmarks together only when it helps consistency,
  such as `adam` and `adamw`, BLAS variants, stencil variants, or crypto
  variants. Otherwise distribute work to reduce contention.

Subagent prompt requirements:

* Name the exact benchmark ids assigned.
* Name the exact files the subagent may edit.
* Require evidence-backed classifications and use of controlled vocabulary.
* Require a checkpoint update after each benchmark.
* Require the subagent to return a concise summary listing records written,
  uncertain classifications, validation results, and files changed.
* Require the subagent not to commit. The coordinator commits after review.

Example subagent assignment:

```text
Classify these logical benchmarks for the HeCBench ontology: adam, adamw,
softmax, layernorm, rmsnorm. You own only
ontology/benchmarks/{adam,adamw,softmax,layernorm,rmsnorm}.yaml and matching
ontology/tracking/checkpoints/*.md. Do not edit schema, indexes, source files,
or other benchmark records. Use agent_instrcution_codex_taxonomy.md as the
runbook. For each benchmark, inspect benchmarks.yaml and the relevant
src/<benchmark>-*/ files, write an evidence-backed ontology record, update its
checkpoint, and report open questions. You are not alone in the codebase; do
not revert or overwrite unrelated changes.
```

### 7.3 Per-benchmark commit rule

Commit after finishing each logical benchmark. A benchmark is finished when:

* `ontology/benchmarks/<benchmark>.yaml` exists;
* the record passes schema and controlled-vocabulary checks;
* derived indexes have been regenerated;
* `ontology/tracking/checkpoints/<benchmark>.md` is up to date;
* `ontology/tracking/worklist.yaml`, `status.jsonl`, and either
  `completed.log` or `deferred.yaml` reflect the final status.

Commit exactly the files needed for that benchmark and the derived tracking or
index updates. Do not bundle unrelated benchmark records in the same commit
unless the user explicitly asks for batch commits.

Suggested commit message format:

```text
Add ontology taxonomy for <benchmark>
```

For a partial but intentionally saved record:

```text
Add partial ontology taxonomy for <benchmark>
```

Before committing, append a `committed` event to
`ontology/tracking/status.jsonl` with the expected commit message in `notes`.
This keeps the benchmark record, indexes, and tracking state in one commit. If
the exact git commit hash must be recorded later, add it in a separate audit
pass instead of forcing an extra commit per benchmark.

## 8. Search Interface

The ontology must support simple command-line search without a database.

Required derived files:

* `ontology/indexes/benchmarks.jsonl`: one compact JSON object per benchmark
  containing `id`, `summary`, `available_backends`, `implementation_languages`,
  `benchmark_type`, `scientific_domains`, `algorithm_families`,
  `computational_motifs`, `parallel_patterns`, `resource_bias`, `multi_kernel`,
  `kernel_count`, `keywords`, and `source_dirs`.
* `ontology/indexes/by-category.yaml`: map each scientific domain and suite
  category to benchmark ids.
* `ontology/indexes/by-backend.yaml`: map each backend to benchmark ids.
* `ontology/indexes/by-language.yaml`: map implementation language to ids.
* `ontology/indexes/by-pattern.yaml`: map computational and parallel motifs
  to ids.
* `ontology/indexes/by-resource-bias.yaml`: map resource bias to ids.
* `ontology/indexes/by-kernel-structure.yaml`: map single-kernel,
  multi-kernel, library-call, and host-only classifications to ids.
* `ontology/relationships/similarity_edges.jsonl`: one relationship edge per
  line with source, target, relationship type, score, reasons, and evidence.
* `ontology/relationships/by-relationship-type.yaml`: map relationship types
  to source-target pairs.
* `ontology/relationships/clusters.yaml`: benchmark clusters by algorithm,
  domain, resource profile, and implementation profile.
* `ontology/relationships/method.md`: scoring weights, thresholds, generation
  date, and known limitations.

Suggested similarity weights for generated edges:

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

Use Jaccard similarity for list fields. Use exact match for scalar fields.
Apply boosts for obvious variants:

* `+0.10` for shared normalized name root, such as `softmax` and
  `softmax-online`.
* `+0.08` for suffix variants such as `2d`, `3d`, `batched`, `fused`,
  `online`, `paged`, `ex`, `v2`, or precision suffixes.
* `+0.05` for strong validation compatibility.

Cap scores at 1.0. Keep top 10 neighbors per benchmark in embedded records
and all edges above threshold in relationship indexes. Default threshold:
`0.45`.

Example searches:

```bash
# Find memory-bound CUDA benchmarks.
jq -r 'select(.resource_bias=="memory-bound" and (.available_backends|index("cuda"))) | .id' \
  ontology/indexes/benchmarks.jsonl

# Find multi-kernel machine-learning benchmarks.
jq -r 'select(.multi_kernel==true and (.scientific_domains|index("machine-learning"))) | .id' \
  ontology/indexes/benchmarks.jsonl

# Full-text keyword search across ontology records.
grep -Rni "stencil" ontology/benchmarks ontology/indexes
```

If `jq` is unavailable, use `grep` against YAML files or generate a CSV index
from `benchmarks.jsonl`.

## 9. Review Bar

Before considering a batch complete:

* Spot-check at least three benchmark records against source code.
* Confirm no ontology record references a missing source directory.
* Confirm there are no undefined controlled-vocabulary terms.
* Confirm the search examples work on the generated indexes.
* Keep changes scoped to `ontology/` and taxonomy instruction files unless
  the user explicitly asks for supporting tooling elsewhere.
