# Ontology Progress Report After 200 Benchmarks

Snapshot date: 2026-10-08

Ontology records completed: 206
Benchmarks still pending: 332

This report summarizes the first large ontology-generation checkpoint. The
requested pause point was after 200 benchmarks; the generator had already
committed through `gru2` before it could be stopped, so the analyzed snapshot
contains 206 committed records. The interrupted next benchmark, `haccmk`, was
reset to `pending` because no ontology record had been written.

## Coverage Snapshot

The first 206 records cover the early alphabetical portion of the benchmark
catalogue, from `accuracy` through `gru2`. Each completed benchmark has:

* `ontology/benchmarks/<benchmark>.yaml`
* a restart checkpoint under `ontology/tracking/checkpoints/`
* entries in the derived search indexes under `ontology/indexes/`
* tracking updates in `worklist.yaml`, `status.jsonl`, and `completed.log`
* a per-benchmark git commit

### Backend Coverage

Most completed records have CUDA, HIP, and SYCL implementations. Julia is also
well represented; Mojo, Rust, and Triton appear for a smaller cross-language
subset.

```text
cuda        205 | ##################################################
hip         204 | #################################################
sycl        201 | ################################################
julia       174 | ##########################################
omp         136 | #################################
serial       62 | ###############
mojo         19 | ####
rust         19 | ####
triton       19 | ####
```

### Scientific and Application Domains

Many records are still classified as `statistics` because the generator uses a
conservative fallback when the benchmark name and catalogue category do not
identify a narrower domain. This is expected for first-pass records and should
be refined during manual review.

```text
statistics                 100 | ##################################################
machine-learning            18 | #########
linear-algebra              18 | #########
computational-physics       15 | #######
bioinformatics              12 | ######
graph-analytics             12 | ######
systems                     11 | #####
image-processing             8 | ####
cryptography                 7 | ###
computational-fluid-dynamics 4 | ##
```

### Resource Bias

The first-pass resource model is intentionally cautious. `mixed` dominates
because the generator only assigns `compute-bound`, `memory-bound`,
`latency-bound`, or `synchronization-bound` when the benchmark name or source
tokens strongly indicate that behavior.

```text
mixed                  148 | ##################################################
synchronization-bound   37 | ############
compute-bound           12 | ####
latency-bound            5 | ##
memory-bound             4 | #
```

### Computational Motifs

Dense-array map style dominates this portion of the corpus. Reductions and
atomics are common because many accelerator benchmarks include global counts,
histograms, reductions, or block-level cooperative operations.

```text
dense-array      158 | ##################################################
map              158 | ##################################################
reduction         74 | #######################
atomic-update     41 | #############
matrix-multiply   13 | ####
convolution        9 | ###
scan               2 | #
fft                2 | #
dynamic-programming 2 | #
```

### Kernel Structure and Parallel Patterns

The generator counted named kernels from source-level signals such as
`__global__`, `@triton.jit`, Julia `function` GPU kernels, and Mojo GPU launch
patterns. The average detected kernel count is 6.33 across the completed
records, but this should be treated as a source-structure signal rather than a
precise runtime launch count.

```text
multi-kernel 178 | ##################################################
single-kernel  28 | #######
```

Parallel pattern frequency:

```text
data-parallel-map   206 | ##################################################
multi-stage-kernel  178 | ###########################################
blocked-tile         82 | ####################
parallel-reduction   72 | #################
thread-per-row        1 | #
```

## How Codex Determined Classifications

Codex used a staged evidence model, matching the taxonomy instruction file:

1. Catalogue metadata from `benchmarks.yaml` supplied benchmark ids, suite
   categories, available models when present, test arguments, regexes, and
   timeouts.
2. Source directory names under `src/<benchmark>-<backend>/` supplied the
   backend set and implementation-language set.
3. Primary source files such as `main.cu`, `main.cpp`, `main.jl`, `main.rs`,
   `main.py`, `main.mojo`, `reference.h`, and `kernels.h` were scanned for
   code-level signals.
4. The generator wrote conservative `partial` records when exact scientific
   meaning or resource behavior could not be proven from lightweight evidence.

The code-feature classifier used direct token evidence. Examples:

* CUDA: `__global__`, `threadIdx`, `blockIdx`, `__shared__`,
  `__syncthreads`, `atomic*`, `cudaMalloc`, `cudaMemcpy`, CUB/cuBLAS/cuSPARSE
  includes or calls.
* HIP: HIP allocation/copy APIs, HIP kernels, shared memory, atomics, and
  hipCUB usage.
* OpenMP: `#pragma omp target`, `teams distribute`, `parallel for`,
  `reduction`, `atomic`, and target `map` clauses.
* SYCL: `queue`, `parallel_for`, `nd_range`, USM allocation, accessors,
  `local_accessor`, `atomic_ref`, and explicit waits/events.
* Julia: `CuArray`, `@cuda`, thread/block indexing, `CuStaticSharedArray`,
  `sync_threads`, `CUDA.@atomic`, `@inbounds`, dotted broadcast, views, and
  threading macros.
* Triton: `@triton.jit`, `tl.program_id`, `tl.load`, masks, `tl.atomic*`,
  and `tl.constexpr`.
* Rust and Mojo: runtime/device-context use, unsafe blocks or pointers,
  host-device copies, launch calls, and embedded CUDA/PTX paths.

Domain and motif classification used a controlled keyword map plus source
signals. For example, names containing `gemm`, `spmv`, `blas`, or `matrix`
map toward linear algebra; `aes`, `chacha`, `md5`, or `keccak` map toward
cryptography; `sobel`, `filter`, `gabor`, or `dct` map toward image/signal
processing; `attention`, `softmax`, `layernorm`, `gelu`, or `gru` map toward
machine learning.

Resource-bias labels used conservative rules:

* `compute-bound`: dense matrix multiply, cryptographic rounds, or specialized
  low-precision math names such as FP8/MXFP.
* `memory-bound`: copy/transpose/scatter/gather/stencil-like names or sparse
  vector operations.
* `latency-bound`: graph traversal, random access, tree, or pointer-chasing
  names.
* `synchronization-bound`: strong atomic evidence.
* `mixed`: no single strong signal.

## Interpretation and Next Steps

This checkpoint is useful for search and coarse grouping now, but most records
are first-pass ontology entries rather than final expert annotations. The most
important manual review targets are:

* records classified as `statistics` solely by fallback;
* records with `resource_bias: mixed`;
* records with high kernel counts that may be counting helper functions rather
  than runtime kernels;
* domain-specific mini-apps where the benchmark name is abbreviated;
* library-wrapper workloads where the primary computation is hidden behind a
  vendor call.

Recommended next workflow:

1. Continue automated generation from `haccmk`.
2. Periodically regenerate reports at 300, 400, and full coverage.
3. Use the indexes to select manual-review batches, starting with
   `mixed` resource-bias records and `statistics` fallback records.
4. Promote reviewed records from `quality.completeness: partial` to
   `complete` after source-level validation.

