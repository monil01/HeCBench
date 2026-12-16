# HeCBench-Julia — Running the Julia Benchmarks

HeCBench-Julia is a 537-benchmark corpus with three Julia GPU implementations
per benchmark — **CUDA.jl**, **KernelAbstractions.jl (KA)** and **JACC.jl** —
plus the native CUDA reference. This README explains:

1. What Julia environment to use and how to initialize it
   (**the step that fails most often — read §2 carefully**).
2. How to run a single benchmark in any one abstraction.
3. How to run the audited four-model study that produced the paper's numbers.
4. How to browse the ontology reports.

---

## 1 · Repository layout

```
HeCBench/
├── src/
│   ├── _julia_env/              # Shared CUDA.jl env   (CUDA 6.2.1)
│   ├── _julia_ka_env/           # Shared KA env        (CUDA 6.2.1, KA 0.9.45)
│   ├── _julia_jacc_env/         # Shared JACC env      (CUDA 6.2.1, JACC 1.4.0)
│   │
│   └── <name>-julia/            # Per-benchmark directory
│       ├── <name>-julia-cuda.jl/    # CUDA.jl implementation (main.jl + Makefile)
│       ├── <name>-julia-KA/         # KA implementation
│       ├── <name>-julia-JACC/       # JACC implementation
│       ├── study_native.cu          # Native CUDA reference
│       ├── study_config.json        # Four-model protocol contract
│       └── study_common.jl          # Shared helpers
│
├── tools/
│   ├── verify_portable_julia.py     # Audited four-model runner (five-trial protocol)
│   └── portable_julia_runner.md     # Protocol spec
│
├── ontology/
│   ├── benchmarks/<name>.json       # Per-benchmark ontology record
│   └── reports/
│       ├── ontology_report.html     # 27 interactive property panels
│       └── relationship_graph.html  # 537-node similarity graph
│
└── README_JULIA.md                  # (this file)
```

Each benchmark re-uses the **shared** environments under `src/_julia_*_env/`.
Benchmark directories themselves contain no `Project.toml` — that is
intentional and is why the Makefile passes `--project=../../_julia_*_env`.

---

## 2 · Julia environment setup

### 2.1 · Prerequisites

| Dependency | Required version | Notes |
|---|---|---|
| OS | Linux | Study host uses Ubuntu 22.04 |
| NVIDIA driver | ≥ 550 | Study host: 580.178.04 |
| GPU | CC ≥ 7.0 | Study host: Tesla V100 PCIe 32 GB |
| CUDA toolkit | 12.0 | 12.9 recorded as exception on some benchmarks |
| Julia | **1.12.6** exactly | Pinned by Manifests |
| Python | 3.10+ | Only needed for the four-model runner |

> **Why Julia 1.12.6 exactly.** The three Manifest.toml files pin precise
> transitive-dependency versions. Julia ≥ 1.12.6 will resolve them cleanly;
> earlier minors may refuse to instantiate.

### 2.2 · Install Julia (once per machine)

```bash
curl -fsSL https://install.julialang.org | sh   # juliaup
juliaup add 1.12.6
juliaup default 1.12.6
julia --version         # Julia Version 1.12.6
```

### 2.3 · The three shared environments

Each abstraction has its own environment because their package graphs conflict:

| Path | Purpose | Key packages |
|---|---|---|
| `src/_julia_env/`       | CUDA.jl baseline only                  | CUDA 6.2.1, StaticArrays |
| `src/_julia_ka_env/`    | KA (and CUDA.jl kernels that need KA)  | CUDA 6.2.1, KernelAbstractions 0.9.45, Atomix, StaticArrays |
| `src/_julia_jacc_env/`  | JACC                                   | CUDA 6.2.1, JACC 1.4.0, StaticArrays |

> **Important.** The repo uses `_julia_ka_env` as the default CUDA.jl env
> for benchmarks that mix CUDA.jl with KA kernels; every per-benchmark
> Makefile in a `-cuda.jl/` directory also points there. Only use
> `_julia_env` when you explicitly want the barebones CUDA.jl env.

Each env also ships a `LocalPreferences.toml` that pins the **local** CUDA
runtime (`CUDA_Runtime_jll.local = "true"`) so the default CUDA 13 artifact
is *not* downloaded — the default would not support sm70 (V100). Do not edit
these preferences unless you are moving to a different GPU generation.

### 2.4 · Instantiate the three environments — one-time

Run this exactly once from the repository root:

```bash
cd src

julia --project=_julia_env       -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
julia --project=_julia_ka_env    -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
julia --project=_julia_jacc_env  -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

cd ..
```

Each call does three things:
1. Resolves and downloads pinned package versions from the Manifest.
2. Builds the CUDA.jl artifact binaries (first time only; cached in `~/.julia/`).
3. Precompiles the packages so subsequent benchmark runs do not pay JIT cost.

First run takes **3–10 minutes per env** depending on network and CPU.

### 2.5 · Quick environment sanity check

Verify each environment sees your GPU before running any benchmark:

```bash
# CUDA.jl env
julia --project=src/_julia_ka_env -e 'using CUDA; CUDA.versioninfo()'

# KA env (same CUDA.jl, plus KA)
julia --project=src/_julia_ka_env -e 'using KernelAbstractions, CUDA; println(CUDA.devices())'

# JACC env
julia --project=src/_julia_jacc_env -e 'using JACC, CUDA; println(JACC.default_backend())'
```

All three should print a CUDA device line and no error. If `versioninfo()`
says `CUDA runtime: not installed`, re-check `LocalPreferences.toml` and
that your system has `nvcc` on the PATH.

### 2.6 · Common environment failures

| Symptom | Cause | Fix |
|---|---|---|
| `Unsatisfiable requirements detected for package CUDA_Runtime_jll` | Wrong Julia minor | Switch to 1.12.6 with juliaup |
| `CUDA runtime version 13.x` prints during instantiate | `LocalPreferences.toml` overridden | `rm ~/.julia/environments/.../LocalPreferences.toml`; re-copy from `src/_julia_ka_env/` |
| `UndefVarError: @cuda not defined` at benchmark start | Wrong env active | Pass `--project=../../_julia_ka_env` (or `_julia_env`), not a global env |
| `could not load library "libcuda.so.1"` | Driver / library mismatch | `ldconfig -p \| grep libcuda` then install the matching NVIDIA driver |
| First trial takes minutes, trials 2–5 fast | Normal JIT warm-up | Protocol discards trial 1; don't optimize this away |
| JACC errors on `JACC.shared(...)` | API drift | Confirm JACC 1.4.0 (`using JACC; pkgversion(JACC)`); the API in newer JACC differs |
| Each `julia --project=...` compiles from scratch | Precompile not run | Re-run §2.4 with `Pkg.precompile()` appended |

---

## 3 · Running one benchmark in one abstraction

Every benchmark directory ships a `Makefile` with a `run` target. The target
takes care of `--project` wiring so you never have to type the env path.

### 3.1 · CUDA.jl

```bash
cd src/heat-julia/heat-julia-cuda.jl
make run
# expands to: julia --project=../../_julia_ka_env main.jl
```

### 3.2 · KA

```bash
cd src/heat-julia/heat-julia-KA
make run
# expands to: julia --project=../../_julia_ka_env main.jl
```

### 3.3 · JACC

```bash
cd src/heat-julia/heat-julia-JACC
make run
# expands to: julia --project=../../_julia_jacc_env main.jl
```

Each `main.jl` prints its own trial output (format varies per benchmark).
This is the fastest way to confirm a single benchmark works end-to-end.

### 3.4 · Running with a specific GPU

The runner's protocol sets `CUDA_VISIBLE_DEVICES=6` to pin the study GPU.
For manual runs, do the same:

```bash
CUDA_VISIBLE_DEVICES=0 make run
```

---

## 4 · The audited four-model study (reproduces the paper's numbers)

The authoritative runner is `tools/verify_portable_julia.py`. It executes
native CUDA + the three Julia abstractions back-to-back under one contract,
enforces the five-trial protocol (L1–L10 in the paper), and writes a signed
run bundle.

### 4.1 · Run one benchmark

From the repository root:

```bash
python3 tools/verify_portable_julia.py \
        --config src/heat-julia/study_config.json
```

What happens, step by step:

1. **Reads** `study_config.json` — shared-input contract, atol/rtol, exact
   build/command arrays for `cuda`, `cuda_jl`, `ka`, `jacc`.
2. **Acquires** the study-wide GPU lock `/tmp/hecbench-julia-study-gpu.lock`
   (fcntl advisory) so only one measurement runs at a time.
3. **Builds** the native reference: `nvcc -O3 -arch=sm_70 study_native.cu`
   in a temporary directory (sm70 is the V100 default).
4. **Launches** each model from an isolated working directory. Each
   `main.jl` / `study.jl` must emit exactly five lines of the form
   `STUDY_TRIAL { "trial": N, "time_seconds": ..., "correct": true, ... }`.
5. **Discards** trial 1 (JIT / warm-up) and averages trials 2–5.
6. **Records** the result only if all five trials pass layered checks L1–L10.
7. **Writes** a run bundle under `.porting-state/portable_julia/` with
   per-trial hashes, raw output artifacts and the resolved config.

### 4.2 · Discovery helpers

```bash
# List candidate source paths for a benchmark
python3 tools/verify_portable_julia.py --discover heat

# Export the resolved JSON the runner used downstream
python3 tools/verify_portable_julia.py --export
```

### 4.3 · Batch over the full corpus

```bash
# From repo root
for cfg in src/*-julia/study_config.json; do
  echo "=== $cfg ==="
  python3 tools/verify_portable_julia.py --config "$cfg" \
       || echo "FAIL: $cfg"
done | tee results.log
```

On a single V100 the full 537-benchmark sweep takes several hours. The
advisory lock serializes GPU access, so you can safely launch this in
`tmux` and leave it.

### 4.4 · Reading the run bundle

After a run, inspect:

```
.porting-state/portable_julia/<benchmark>/<configuration_id>/
├── run.json              # Resolved config + tool SHA256
├── results.json          # Per-trial numbers for all four models
├── stdout_<model>.log    # Captured stdout (STUDY_TRIAL lines + anything else)
├── stderr_<model>.log    # Captured stderr
└── outputs/              # Raw output artifacts (hashed)
```

`results.json` is the canonical source for the paper's numbers.

---

## 5 · Ontology reports

> # :warning: &nbsp; YOU **MUST DOWNLOAD** THE HTML FILES TO SEE THEM PROPERLY
>
> ### :arrow_down: &nbsp; **Do not click them in GitHub's web view.**
>
> GitHub renders large HTML files as raw text and strips the JavaScript that
> powers the filters, graph layout and per-token evidence panels. **Clone the
> repository** (or download the two files via the raw link **and save them
> locally**), then open the local copy in Firefox, Chrome, Safari or Edge.
>
> ```bash
> git clone https://github.com/monil01/HeCBench.git
> cd HeCBench
> git switch refactor_coverage_julia
> xdg-open ontology/reports/ontology_report.html        # Linux
> open     ontology/reports/ontology_report.html        # macOS
> start    ontology/reports/ontology_report.html        # Windows
> ```
>
> **Without the download step, the reports are unusable.**

Two self-contained HTML viewers — download them (see the box above), then
open the local file in any modern browser. No server needed.

### 5.1 · Per-field explorer

```
ontology/reports/ontology_report.html
```

27 interactive panels, one per scientific or implementation field: scientific
family, mathematical method, storage precision, work-item mapping, memory
model, atomics/reductions, backend availability, output validation, kernel
count, dependency kind, code structure, etc. Filter by family × precision ×
verification outcome and inspect per-benchmark entries.

### 5.2 · Relationship graph

```
ontology/reports/relationship_graph.html
```

537-node graph with three similarity views over the same nodes:

- **Jaccard** — scientific-family-gated shortlist. Family 0.45 + task 0.25 +
  method 0.30 by default.
- **Implementation-Jaccard** — same framework, over implementation fields.
- **All-property TF-IDF cosine** — 21,408-term namespaced vocabulary over
  scientific intent, implementation and verification tokens.

A link is retained if it is in either endpoint's top-5. Switch between views,
filter by family / implementation class / verification outcome, and follow
each edge to per-token evidence.

### 5.3 · Machine-readable records

```
ontology/benchmarks/<name>.json
```

Each JSON binds, for one benchmark:

- One shared scientific record (9 normalized properties).
- Three per-model implementation records (25 normalized properties each).
- Verification outcomes under L1–L10.
- Timing summary (mean of trials 2–5, per model).
- Provenance: source revisions, environment hashes, protocol version.

Load with any JSON library — the fields follow the schema listed in
`ontology/schema/` and summarized in the paper's Table 1.

### 5.4 · Example — finding "benchmarks similar to Heat"

1. Open `relationship_graph.html`.
2. Search for `heat` in the node list.
3. Switch the view selector to **All-property cosine**.
4. Inspect Heat's five retained neighbors: four PDE-continuum peers plus
   `thomas` (a tridiagonal solver — cross-family bridge because implicit
   heat time-stepping reduces to a tridiagonal solve).
5. Click any edge to see the token evidence the similarity is built on.

---

## 6 · Smoke test: "does my install work?"

Three commands, in order, from the repo root:

```bash
# (a) Environments instantiate cleanly
julia --project=src/_julia_ka_env -e 'using CUDA, KernelAbstractions; println("KA env OK")'
julia --project=src/_julia_jacc_env -e 'using CUDA, JACC; println("JACC env OK")'

# (b) One make-run works
(cd src/heat-julia/heat-julia-KA && make run)

# (c) One audited four-model run works
python3 tools/verify_portable_julia.py --config src/heat-julia/study_config.json
```

If all three succeed, the whole corpus will run.

---

## 7 · Where to look when things go wrong

| Problem | First place to look |
|---|---|
| Env won't instantiate | `~/.julia/logs/` and the Pkg stacktrace; re-check Julia version |
| `make run` can't find project | You are in the wrong directory — Makefiles use `../../_julia_*_env` |
| Native build fails | `nvcc --version`; try `nvcc -arch=sm_80 ...` if not on V100 |
| Four-model runner hangs | `/tmp/hecbench-julia-study-gpu.lock` held by a dead process; remove and retry |
| STUDY_TRIAL `correct:false` | Per-trial JSON under `.porting-state/portable_julia/`; check `max_abs_error` vs the config's `atol`/`rtol` |
| First trial is minutes long | Normal — JIT warm-up. The protocol discards it. |
| Ontology report doesn't render | Open the HTML directly in a modern browser (Firefox / Chrome / Safari); don't open through a file-sync web viewer |

