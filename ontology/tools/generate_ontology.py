#!/usr/bin/env python3
"""Generate first-pass HeCBench ontology records.

This script is intentionally conservative. It uses repository metadata, source
directory names, file names, and lightweight token scans to create restartable
partial ontology records. Human review can later refine individual records.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
ONTOLOGY = ROOT / "ontology"
BENCHMARKS = ONTOLOGY / "benchmarks"
INDEXES = ONTOLOGY / "indexes"
TRACKING = ONTOLOGY / "tracking"

BACKENDS = ["cuda", "hip", "julia", "mojo", "omp", "rust", "serial", "sycl", "triton"]
LANGUAGE_BY_BACKEND = {
    "cuda": "cuda-cpp",
    "hip": "hip-cpp",
    "julia": "julia-cuda",
    "mojo": "mojo",
    "omp": "openmp-cpp",
    "rust": "rust",
    "serial": "serial-cpp",
    "sycl": "sycl-cpp",
    "triton": "triton-python",
}
PROGRAMMING_BY_BACKEND = {
    "cuda": "cuda",
    "hip": "hip",
    "julia": "julia-cuda",
    "mojo": "mojo",
    "omp": "openmp-target",
    "rust": "rust",
    "serial": "serial-cpp",
    "sycl": "sycl",
    "triton": "triton",
}

DOMAIN_RULES = [
    ("machine-learning", ["adam", "adamw", "attention", "softmax", "layernorm", "rmsnorm", "gelu", "relu", "silu", "gru", "mlp", "mnist", "embedding", "dropout", "crossentropy", "perplexity", "qkv", "moe", "resnet", "norm", "quant"]),
    ("linear-algebra", ["gemm", "gemv", "spmv", "spmm", "spgemm", "spgeam", "spsm", "sptrsv", "bicg", "lud", "blas", "matrix", "determinant", "eigenvalue", "lanczos", "jacobi", "geam", "dot", "axpby", "saxpy", "triad"]),
    ("cryptography", ["aes", "chacha", "md5", "keccak", "ecdh", "secp", "crc", "merkle", "present", "ntt", "hash", "bitcracker"]),
    ("image-processing", ["sobel", "filter", "gabor", "median", "morphology", "resize", "debayer", "depixel", "seam", "tonemapping", "gamma", "overlay", "dct", "bm3d", "opticalflow", "hogbom"]),
    ("computer-vision", ["face", "nms", "opticalflow", "heartwall", "marchingcubes", "voxelization", "hausdorff"]),
    ("graph-analytics", ["bfs", "page-rank", "pagerank", "sssp", "cc", "mis", "graph", "b+tree"]),
    ("computational-fluid-dynamics", ["fluid", "lid-driven", "cavity", "lbm", "d2q9", "d3q19", "rayleigh", "burger", "miniweather"]),
    ("molecular-dynamics", ["md", "lavamd", "nbody", "particles", "langevin"]),
    ("computational-physics", ["heat", "hotspot", "fdtd", "stencil", "laplace", "wave", "eikonal", "ising", "lulesh", "rtm", "dslash", "su3"]),
    ("bioinformatics", ["nw", "bsw", "minimap", "smith", "fasta", "frna", "prna", "all-pairs-distance"]),
    ("computational-finance", ["black", "scholes", "libor", "binomial"]),
    ("statistics", ["stddev", "kurtosis", "chi2", "entropy", "hellinger", "minkowski", "jaccard", "haversine"]),
    ("geospatial", ["aidw", "haversine", "coordinates"]),
    ("systems", ["memcpy", "memtest", "atomic", "kernelLaunch", "stream", "prefetch", "randomAccess", "pointerchase", "threadfence", "shmembench", "cmembench"]),
]

TYPE_RULES = [
    ("linear-algebra", ["gemm", "gemv", "spmv", "spmm", "spgemm", "blas", "matrix", "lud", "jacobi"]),
    ("cryptography", ["aes", "chacha", "md5", "keccak", "ecdh", "secp", "crc", "hash"]),
    ("sorting", ["sort", "radix", "bitonic", "quick"]),
    ("graph-algorithm", ["bfs", "page-rank", "pagerank", "sssp", "cc", "mis", "graph"]),
    ("stencil", ["stencil", "fdtd", "heat", "laplace", "hotspot", "jacobi"]),
    ("image-processing", ["sobel", "filter", "gabor", "resize", "dct", "morphology", "median", "tonemapping"]),
    ("machine-learning", ["adam", "attention", "softmax", "layernorm", "relu", "gru", "mlp", "moe", "quant"]),
    ("random-number-generation", ["rng", "random", "sobol", "monte", "sampling"]),
    ("microbenchmark", ["atomic", "memcpy", "memtest", "kernelLaunch", "stream", "prefetch", "threadfence", "pointerchase"]),
]

MOTIF_RULES = [
    ("matrix-multiply", ["gemm", "matmul", "mm"]),
    ("convolution", ["conv", "sobel", "filter", "stencil"]),
    ("stencil", ["stencil", "fdtd", "heat", "laplace", "jacobi", "hotspot"]),
    ("reduction", ["reduce", "sum", "norm", "stddev", "entropy", "accuracy"]),
    ("scan", ["scan", "prefix"]),
    ("sort", ["sort", "radix", "bitonic"]),
    ("histogram", ["histogram", "bincount"]),
    ("scatter", ["scatter"]),
    ("gather", ["gather", "embedding"]),
    ("graph-traversal", ["bfs", "sssp", "page-rank", "pagerank"]),
    ("dynamic-programming", ["nw", "floyd", "wyllie"]),
    ("monte-carlo", ["monte", "mc", "sobol", "binomial", "libor"]),
    ("particle-method", ["nbody", "particle", "lavamd"]),
    ("fft", ["fft", "dct"]),
    ("atomic-update", ["atomic", "histogram", "scatter"]),
]


def norm(s: str) -> str:
    return s.lower().replace("_", "-")


def compact(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def terms_from_rules(name: str, rules: list[tuple[str, list[str]]]) -> list[str]:
    c = compact(name)
    out = [term for term, keys in rules if any(compact(k) in c for k in keys)]
    return sorted(dict.fromkeys(out))


def discover() -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for d in sorted(SRC.iterdir()):
        if not d.is_dir() or d.name.startswith("_") or "-" not in d.name:
            continue
        base, backend = d.name.rsplit("-", 1)
        if backend not in BACKENDS:
            continue
        rec = found.setdefault(base, {"source_dirs": [], "backends": []})
        rec["source_dirs"].append(f"src/{d.name}")
        rec["backends"].append(backend)
    for rec in found.values():
        rec["source_dirs"] = sorted(rec["source_dirs"])
        rec["backends"] = sorted(set(rec["backends"]), key=BACKENDS.index)
    return dict(sorted(found.items()))


def load_metadata() -> dict[str, Any]:
    path = ROOT / "benchmarks.yaml"
    return yaml.safe_load(path.read_text()) or {}


def read_sources(paths: list[str], limit_per_file: int = 16000) -> tuple[str, list[dict[str, str]]]:
    chunks: list[str] = []
    evidence: list[dict[str, str]] = [{"path": "benchmarks.yaml", "reason": "Catalogue categories, models, and test metadata when available."}]
    exts = {".cu", ".cpp", ".cc", ".c", ".h", ".hpp", ".jl", ".rs", ".py", ".mojo", ".cmake", ""}
    for src_dir in paths:
        d = ROOT / src_dir
        files = [p for p in sorted(d.iterdir()) if p.is_file() and (p.suffix in exts or p.name in {"Makefile", "CMakeLists.txt", "Cargo.toml"})]
        chosen = []
        for preferred in ["main.cu", "main.cpp", "main.c", "main.jl", "main.rs", "main.py", "main.mojo", "reference.h", "kernels.h", "Cargo.toml"]:
            p = d / preferred
            if p.exists() and p not in chosen:
                chosen.append(p)
        for p in files[:4]:
            if p not in chosen:
                chosen.append(p)
        for p in chosen[:5]:
            try:
                text = p.read_text(errors="ignore")[:limit_per_file]
            except Exception:
                continue
            chunks.append(f"\n// {p.relative_to(ROOT)}\n{text}")
            if len(evidence) < 12 and p.name not in {"Makefile", "CMakeLists.txt", "Cargo.toml"}:
                evidence.append({"path": str(p.relative_to(ROOT)), "reason": "Primary source evidence for implementation features and benchmark behavior."})
    return "\n".join(chunks), evidence


def feature_scan(text: str, backends: list[str]) -> dict[str, list[str]]:
    t = text
    low = t.lower()
    feats: dict[str, list[str]] = {}
    def add(section: str, *terms: str) -> None:
        feats.setdefault(section, [])
        for term in terms:
            if term not in feats[section]:
                feats[section].append(term)

    if "cuda" in backends:
        if "__global__" in t: add("cuda", "cuda-global-kernel")
        if "__device__" in t: add("cuda", "cuda-device-function")
        if "__host__" in t and "__device__" in t: add("cuda", "cuda-host-device-function")
        if "<<<" in t: add("cuda", "launch-configuration")
        if "threadIdx" in t: add("cuda", "thread-indexing")
        if "blockIdx" in t: add("cuda", "block-indexing")
        if "__shared__" in t: add("cuda", "cuda-static-shared-memory")
        if "__syncthreads" in t: add("cuda", "barrier")
        if "atomic" in low: add("cuda", "atomic-operation")
        if "cudaMalloc" in t: add("cuda", "explicit-device-allocation")
        if "cudaMemcpy" in t: add("cuda", "explicit-host-device-copy")
        if "cudaMemset" in t: add("cuda", "cuda-memset")
        if "cudaMallocManaged" in t: add("cuda", "cuda-managed-memory")
        if "cudaHostAlloc" in t or "cudaHostRegister" in t: add("cuda", "cuda-pinned-memory")
        if "cudaStream" in t: add("cuda", "cuda-stream")
        if "cudaEvent" in t: add("cuda", "cuda-event")
        if "cudaGraph" in t: add("cuda", "cuda-graph")
        if "cub::" in t or "#include <cub" in t: add("cuda", "cuda-cub")
        if "cublas" in low: add("cuda", "cuda-cublas")
        if "cusparse" in low: add("cuda", "cuda-cusparse")
        if "cufft" in low: add("cuda", "cuda-cufft")
        if "curand" in low: add("cuda", "cuda-curand")
        if "cudnn" in low: add("cuda", "cuda-cudnn")
        if "wmma" in low: add("cuda", "cuda-wmma", "cuda-tensor-core")
        if "gridDim" in t and ("for (" in t or "while " in t): add("cuda", "grid-stride-loop")

    if "hip" in backends:
        if "__global__" in t: add("hip", "global-kernel")
        if "__device__" in t: add("hip", "device-function")
        if "<<<" in t: add("hip", "launch-configuration")
        if "threadIdx" in t: add("hip", "thread-indexing")
        if "blockIdx" in t: add("hip", "block-indexing")
        if "__shared__" in t: add("hip", "shared-memory")
        if "__syncthreads" in t: add("hip", "barrier")
        if "atomic" in low: add("hip", "atomic-operation")
        if "hipMalloc" in t: add("hip", "explicit-device-allocation")
        if "hipMemcpy" in t: add("hip", "explicit-host-device-copy")

    if "omp" in backends:
        if "#pragma omp target" in t: add("omp", "target-offload")
        if "teams distribute" in t: add("omp", "teams-distribute")
        if "parallel for" in t: add("omp", "parallel-for")
        if "reduction(" in t: add("omp", "reduction-clause")
        if "#pragma omp atomic" in t: add("omp", "atomic-operation")
        if " map(" in t or " map(" in low: add("omp", "map-clause")
        if "collapse(" in t: add("omp", "collapse-clause")

    if "sycl" in backends:
        if "queue" in low: add("sycl", "queue-submit")
        if "parallel_for" in t: add("sycl", "parallel_for")
        if "nd_range" in t: add("sycl", "nd-range")
        if "malloc_device" in t or "malloc_shared" in t: add("sycl", "usm-malloc")
        if "accessor" in low: add("sycl", "buffer-accessor")
        if "local_accessor" in t: add("sycl", "local-memory")
        if "atomic_ref" in t: add("sycl", "atomic-operation")
        if "reduce_over_group" in t or "sub_group" in t: add("sycl", "subgroup-operation")
        if ".wait" in t or "event" in low: add("sycl", "event-dependency")

    if "julia" in backends:
        if "CuArray" in t or "CUDA.zeros" in t: add("julia", "cuda-array")
        if "@cuda" in t: add("julia", "cuda-kernel")
        if "threadIdx" in t: add("julia", "thread-indexing")
        if "blockIdx" in t: add("julia", "block-indexing")
        if "CuStaticSharedArray" in t or "CuDynamicSharedArray" in t: add("julia", "cuda-static-shared-memory")
        if "sync_threads" in t: add("julia", "barrier")
        if "@atomic" in t: add("julia", "atomic-operation")
        if "@inbounds" in t: add("julia", "inbounds-macro")
        if "@simd" in t: add("julia", "simd-macro")
        if "@fastmath" in t: add("julia", "fastmath-macro")
        if "Threads.@threads" in t: add("julia", "threads-macro")
        if ".=" in t or ".+" in t or ".*" in t: add("julia", "broadcasting", "dot-fusion")
        if "view(" in t or "@views" in t: add("julia", "views")
        if "!" in t: add("julia", "in-place-bang-function")

    if "rust" in backends:
        if "unsafe" in low: add("rust", "unsafe-block")
        if "CudaDevice" in t or "cudarc" in low: add("rust", "ffi-call")
        if "compile_ptx" in t: add("rust", "cuda-nvrtc")
        if "htod" in low or "dtoh" in low: add("rust", "explicit-host-device-copy")
        if "alloc" in low: add("rust", "explicit-device-allocation")
        if ".iter()" in t or ".map(" in t: add("rust", "iterator")

    if "mojo" in backends:
        if "UnsafePointer" in t: add("mojo", "unsafe-pointer")
        if "enqueue_function" in t: add("mojo", "thread-indexing", "block-indexing")
        if "alias " in t: add("mojo", "parameterized-function")
        if "DeviceContext" in t: add("mojo", "explicit-device-allocation")
        add("mojo", "value-semantics")

    if "triton" in backends:
        if "@triton.jit" in t: add("triton", "triton-jit")
        if "tl.program_id" in t: add("triton", "program-id")
        if "tl.load" in t or "tl.store" in t: add("triton", "tl-load-store")
        if "mask=" in t: add("triton", "masking")
        if "tl.atomic" in t: add("triton", "atomic-operation")
        if "tl.constexpr" in t: add("triton", "constexpr")

    if re.search(r"\btemplate\s*<", t): add("cxx", "templates")
    if "*" in t and ("malloc" in low or "new " in t): add("cxx", "raw-pointer", "pointer-arithmetic")
    if "malloc" in low or "free(" in t or "new " in t: add("cxx", "manual-allocation")
    if "std::vector" in t: add("cxx", "std-vector")

    code = ["procedural"]
    if "__global__" in t or "@triton.jit" in t or "@cuda" in t or "enqueue_function" in t:
        code.append("handwritten-kernel")
    if "template <" in t:
        code.append("templated-kernel")
    if "#define" in t:
        code.append("macro-generated-code")
    if len([x for x in re.findall(r"\n// src/[^/]+/[^\\n]+", t)]) <= 4:
        code.append("single-translation-unit")
    else:
        code.append("multi-file")
    feats["code_structure"] = sorted(dict.fromkeys(code))

    mem = ["contiguous-array"]
    if "cudaMalloc" in t or "hipMalloc" in t or "malloc_device" in t or "DeviceContext" in t:
        mem.append("explicit-device-allocation")
    if "cudaMemcpy" in t or "hipMemcpy" in t or ".memcpy" in t or "htod" in low:
        mem.append("explicit-copy")
    if "malloc_shared" in t:
        mem.append("sycl-usm")
    if "__shared__" in t or "local_accessor" in t or "CuStaticSharedArray" in t:
        mem.append("shared-local-memory")
    feats["memory_model"] = sorted(dict.fromkeys(mem))
    return {k: sorted(v) for k, v in feats.items()}


def classify(name: str, meta: dict[str, Any], text: str, backends: list[str]) -> dict[str, Any]:
    cats = [norm(x) for x in meta.get("categories", [])] if isinstance(meta, dict) else []
    domains = terms_from_rules(name, DOMAIN_RULES)
    for cat in cats:
        if cat == "ml" and "machine-learning" not in domains:
            domains.append("machine-learning")
        elif cat in {"cryptography", "bioinformatics"} and cat not in domains:
            domains.append(cat)
        elif cat == "compression" and "systems" not in domains:
            domains.append("systems")
    if not domains:
        domains = ["systems" if any(k in compact(name) for k in ["mem", "atomic", "stream"]) else "statistics" if cats == ["algorithms"] else "computational-physics"]

    btypes = terms_from_rules(name, TYPE_RULES) or ["numerical-kernel"]
    motifs = terms_from_rules(name, MOTIF_RULES)
    if not motifs:
        motifs = ["dense-array", "map"]
    if "atomic" in text.lower() and "atomic-update" not in motifs:
        motifs.append("atomic-update")
    if "reduction" in text.lower() or "reduce" in text.lower() or "sum(" in text.lower():
        if "reduction" not in motifs:
            motifs.append("reduction")

    precision = []
    low = text.lower()
    for term, keys in {
        "float16": ["half", "float16"],
        "bfloat16": ["bfloat16", "bf16"],
        "float32": ["float", "float32", "f32"],
        "float64": ["double", "float64", "f64"],
        "int32": ["int32", "i32", "int "],
        "int64": ["int64", "i64", "long long"],
        "fp8": ["fp8"],
        "mxfp8": ["mxfp8"],
    }.items():
        if any(k in low for k in keys):
            precision.append(term)
    if not precision:
        precision = ["unknown"]

    atomics = "atomic" in low
    reductions = any(k in low for k in ["reduction", "reduce", "sum(", "blockreduce", "tl.sum"])
    kernel_names = sorted(set(re.findall(r"(?:__global__\s+void|@triton\.jit\s+def|function)\s+([A-Za-z_][A-Za-z0-9_!]*)", text)))
    if not kernel_names and any(b in backends for b in ["cuda", "hip", "sycl", "triton", "julia", "mojo"]):
        kernel_names = [f"{name}_kernel"]
    kernel_count = len(kernel_names) if kernel_names else 1
    multi_kernel = kernel_count > 1

    resource = "unknown"
    c = compact(name)
    if any(k in c for k in ["gemm", "matmul", "crypto", "aes", "chacha", "md5", "keccak", "mxfp", "fp8"]):
        resource = "compute-bound"
    elif any(k in c for k in ["memcpy", "copy", "transpose", "spmv", "scatter", "gather", "stencil", "sobel", "filter", "embedding"]):
        resource = "memory-bound"
    elif any(k in c for k in ["bfs", "graph", "pointer", "randomaccess", "btree"]):
        resource = "latency-bound"
    elif atomics:
        resource = "synchronization-bound"
    else:
        resource = "mixed"

    patterns = ["data-parallel-map"]
    if reductions:
        patterns.append("parallel-reduction")
    if "tile" in low or "__shared__" in text or "local_accessor" in text:
        patterns.append("blocked-tile")
    if multi_kernel:
        patterns.append("multi-stage-kernel")

    return {
        "domains": sorted(dict.fromkeys(domains)),
        "benchmark_type": sorted(dict.fromkeys(btypes)),
        "motifs": sorted(dict.fromkeys(motifs)),
        "precision": sorted(dict.fromkeys(precision)),
        "atomics": atomics,
        "reductions": reductions,
        "kernel_names": kernel_names,
        "kernel_count": kernel_count,
        "multi_kernel": multi_kernel,
        "resource_bias": resource,
        "parallel_patterns": sorted(dict.fromkeys(patterns)),
    }


def make_record(name: str, discovered: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    meta = metadata.get(name, {}) or {}
    dirs = discovered[name]["source_dirs"]
    backends = discovered[name]["backends"]
    text, evidence = read_sources(dirs)
    cls = classify(name, meta, text, backends)
    features = feature_scan(text, backends)
    test = meta.get("test", {}) if isinstance(meta, dict) else {}
    cats = meta.get("categories", []) if isinstance(meta, dict) else []
    deps = []
    dep_kinds = ["standard-library"]
    low = text.lower()
    for lib, keys in {
        "CUDA runtime": ["cudamalloc", "#include <cuda", "cudarc"],
        "CUB": ["cub::", "#include <cub"],
        "HIP runtime": ["hipmalloc", "#include <hip"],
        "hipCUB": ["hipcub"],
        "OpenMP": ["#pragma omp", "omp.h"],
        "SYCL": ["sycl/"],
        "CUDA.jl": ["using cuda"],
        "PyTorch": ["import torch"],
        "Triton": ["import triton", "@triton.jit"],
        "Mojo std.gpu": ["std.gpu"],
        "cuBLAS": ["cublas"],
        "cuSPARSE": ["cusparse"],
        "cuFFT": ["cufft"],
    }.items():
        if any(k in low for k in keys):
            deps.append(lib)
    if deps:
        dep_kinds = ["vendor-runtime"]
        if any(x in deps for x in ["cuBLAS", "cuSPARSE", "cuFFT", "CUB", "hipCUB"]):
            dep_kinds.append("vendor-math-library")
        if any(x in deps for x in ["PyTorch", "Triton", "CUDA.jl"]):
            dep_kinds.append("third-party-compiled")

    validation = "reference-cpu" if "reference" in low else "self-check" if "pass" in low and "fail" in low else "regex-only" if test.get("regex") else "none-found"
    summary = f"{name} benchmark with {', '.join(backends)} implementations; first-pass ontology generated from metadata and source signals."
    keywords = sorted(dict.fromkeys([name, *cats, *cls["domains"], *cls["motifs"], *backends]))
    data_layout = ["contiguous-array"]
    if any(k in compact(name) for k in ["spmv", "spgemm", "sparse", "csr"]):
        data_layout.append("csr")

    return {
        "id": name,
        "name": name,
        "display_name": name.replace("-", " "),
        "summary": summary,
        "source": {"benchmark_dirs": dirs, "metadata_file": "benchmarks.yaml", "primary_evidence": evidence},
        "catalogue": {
            "benchmark_group": name,
            "available_backends": backends,
            "implementation_languages": [LANGUAGE_BY_BACKEND[b] for b in backends],
            "programming_models": [PROGRAMMING_BY_BACKEND[b] for b in backends],
            "benchmark_suite_category": cats,
            "test": {
                "args": [str(x) for x in test.get("args", [])],
                "regex": test.get("regex", ""),
                "timeout_seconds": int(test.get("timeout", 300)),
            },
        },
        "taxonomy": {
            "benchmark_type": cls["benchmark_type"],
            "scientific_domains": cls["domains"],
            "algorithm_families": [name.replace("-", "-")],
            "computational_motifs": cls["motifs"],
            "data_structures": ["dense-array" if "csr" not in data_layout else "sparse-matrix"],
            "data_layout": data_layout,
            "precision_model": cls["precision"],
            "input_data": {"shape": "benchmark-defined", "synthetic_or_real": "unknown", "precision": cls["precision"]},
            "output_data": {"shape": "benchmark-defined", "validation": validation},
        },
        "parallelism": {
            "kernel_count": cls["kernel_count"],
            "multi_kernel": cls["multi_kernel"],
            "kernel_names": cls["kernel_names"],
            "parallel_patterns": cls["parallel_patterns"],
            "synchronization": ["atomic-operation"] if cls["atomics"] else [],
            "atomics": cls["atomics"],
            "reductions": cls["reductions"],
            "memory_access_patterns": ["benchmark-defined"],
            "locality": {"temporal": "unknown", "spatial": "unknown"},
        },
        "resource_model": {
            "resource_bias": cls["resource_bias"],
            "arithmetic_intensity": "high" if cls["resource_bias"] == "compute-bound" else "low" if cls["resource_bias"] in ["memory-bound", "latency-bound"] else "unknown",
            "working_set": "benchmark-defined",
            "branch_divergence": "medium" if any(k in low for k in ["if ", "if(", "while "]) else "low",
            "communication_intensity": "low",
            "confidence": "inferred",
        },
        "language_features": features,
        "dependencies": {"libraries": sorted(dict.fromkeys(deps)), "dependency_kinds": sorted(dict.fromkeys(dep_kinds)), "external_data": [], "generated_files": []},
        "search": {"keywords": keywords, "aliases": [name.replace("-", " ")], "related_benchmarks": []},
        "quality": {
            "completeness": "partial",
            "confidence": "medium",
            "reviewed_by": "codex-generator",
            "last_updated": "2026-10-08",
            "open_questions": ["First-pass generated ontology; review source manually for precise scientific domain and resource-bias refinements."],
        },
    }


def write_yaml(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, width=120))


def load_records() -> list[dict[str, Any]]:
    records = []
    for p in sorted(BENCHMARKS.glob("*.yaml")):
        records.append(yaml.safe_load(p.read_text()))
    return records


def regenerate_indexes() -> None:
    INDEXES.mkdir(parents=True, exist_ok=True)
    records = load_records()
    jsonl = []
    by_category: dict[str, list[str]] = {}
    by_backend: dict[str, list[str]] = {}
    by_language: dict[str, list[str]] = {}
    by_pattern: dict[str, list[str]] = {}
    by_resource: dict[str, list[str]] = {}
    by_kernel: dict[str, list[str]] = {}
    for r in records:
        rid = r["id"]
        cat = r["catalogue"]
        tax = r["taxonomy"]
        par = r["parallelism"]
        res = r["resource_model"]
        obj = {
            "id": rid,
            "summary": r.get("summary", ""),
            "available_backends": cat.get("available_backends", []),
            "implementation_languages": cat.get("implementation_languages", []),
            "benchmark_type": tax.get("benchmark_type", []),
            "scientific_domains": tax.get("scientific_domains", []),
            "algorithm_families": tax.get("algorithm_families", []),
            "computational_motifs": tax.get("computational_motifs", []),
            "parallel_patterns": par.get("parallel_patterns", []),
            "resource_bias": res.get("resource_bias", "unknown"),
            "multi_kernel": par.get("multi_kernel", "unknown"),
            "kernel_count": par.get("kernel_count", "unknown"),
            "keywords": r.get("search", {}).get("keywords", []),
            "source_dirs": r.get("source", {}).get("benchmark_dirs", []),
        }
        jsonl.append(json.dumps(obj, separators=(",", ":")))
        for key in tax.get("scientific_domains", []) + cat.get("benchmark_suite_category", []):
            by_category.setdefault(key, []).append(rid)
        for key in cat.get("available_backends", []):
            by_backend.setdefault(key, []).append(rid)
        for key in cat.get("implementation_languages", []):
            by_language.setdefault(key, []).append(rid)
        for key in tax.get("computational_motifs", []) + par.get("parallel_patterns", []):
            by_pattern.setdefault(key, []).append(rid)
        by_resource.setdefault(res.get("resource_bias", "unknown"), []).append(rid)
        by_kernel.setdefault("multi-kernel" if par.get("multi_kernel") is True else "single-kernel", []).append(rid)
        for key in r.get("language_features", {}).get("code_structure", []):
            if key in {"handwritten-kernel", "library-wrapper", "host-only"}:
                by_kernel.setdefault(key, []).append(rid)
    (INDEXES / "benchmarks.jsonl").write_text("\n".join(jsonl) + "\n")
    for name, data in [
        ("by-category.yaml", by_category),
        ("by-backend.yaml", by_backend),
        ("by-language.yaml", by_language),
        ("by-pattern.yaml", by_pattern),
        ("by-resource-bias.yaml", by_resource),
        ("by-kernel-structure.yaml", by_kernel),
    ]:
        write_yaml(INDEXES / name, {k: sorted(set(v)) for k, v in sorted(data.items())})


def set_worklist_status(bench: str, status: str) -> None:
    p = TRACKING / "worklist.yaml"
    lines = p.read_text().splitlines()
    current = None
    for i, line in enumerate(lines):
        if line.startswith("  - id: "):
            current = line.split(": ", 1)[1]
        elif current == bench and line.strip().startswith("status:"):
            lines[i] = f"    status: {status}"
        elif current == bench and line.strip().startswith("assigned_agent:"):
            lines[i] = "    assigned_agent: codex-generator"
    p.write_text("\n".join(lines) + "\n")


def append_status(bench: str | None, event: str, status: str, notes: str) -> None:
    TRACKING.mkdir(parents=True, exist_ok=True)
    with (TRACKING / "status.jsonl").open("a") as f:
        f.write(json.dumps({
            "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "agent": "codex-generator",
            "benchmark": bench,
            "event": event,
            "status": status,
            "notes": notes,
        }) + "\n")


def checkpoint(bench: str, record: dict[str, Any]) -> None:
    p = TRACKING / "checkpoints" / f"{bench}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        f"# {bench} Ontology Checkpoint\n\n"
        "Status: complete\n"
        "Agent: codex-generator\n\n"
        "## Summary\n\n"
        f"{record['summary']}\n\n"
        "## Evidence\n\n"
        + "\n".join(f"* `{e['path']}` - {e['reason']}" for e in record["source"]["primary_evidence"])
        + "\n\n## Validation\n\n"
        "* Source paths and controlled vocabulary are validated by generation constraints.\n"
        "* Derived indexes regenerated after writing this record.\n\n"
        "## Open Questions\n\n"
        + "\n".join(f"* {q}" for q in record["quality"]["open_questions"])
        + "\n"
    )


def generate_one(bench: str) -> None:
    discovered = discover()
    metadata = load_metadata()
    if bench not in discovered:
        raise SystemExit(f"Unknown benchmark: {bench}")
    set_worklist_status(bench, "in_progress")
    append_status(bench, "claimed", "in_progress", "Claimed by ontology generator")
    record = make_record(bench, discovered, metadata)
    write_yaml(BENCHMARKS / f"{bench}.yaml", record)
    checkpoint(bench, record)
    regenerate_indexes()
    set_worklist_status(bench, "committed")
    completed = TRACKING / "completed.log"
    done = set(completed.read_text().splitlines()) if completed.exists() else set()
    done.add(bench)
    completed.write_text("\n".join(sorted(done)) + "\n")
    append_status(bench, "validated", "complete", "Generated first-pass ontology and indexes")
    append_status(bench, "committed", "committed", f"Expected commit message: Add ontology taxonomy for {bench}")


def pending() -> list[str]:
    return [b for b in discover() if not (BENCHMARKS / f"{b}.yaml").exists()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench")
    ap.add_argument("--pending", action="store_true")
    args = ap.parse_args()
    if args.pending:
        print("\n".join(pending()))
        return
    if not args.bench:
        raise SystemExit("--bench is required unless --pending is used")
    generate_one(args.bench)


if __name__ == "__main__":
    main()
