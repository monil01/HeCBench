# logic-rewrite serial reference

This is a plain C++17 host translation of `../logic-rewrite-cuda`. Build with
`make`; `make run` preserves the original command exactly:

```
./main -c "read ./benchmarks/arithmetic/hyp.aig; resyn2; write hyp_resyn2.aig"
```

The included standard circuit is the original checked-in binary AIGER file:
256 primary inputs, 128 outputs, 214335 AND gates, no latches. SHA256:
`b0be478cd838b5fb7bb91ee695aae9e5e8a6ddb3035f965461bb709c21386549`.
No substitute dataset, external synthesis library, GPU runtime, OpenMP,
threads, or SIMD intrinsics are needed to build or run the benchmark.

The standard resyn2 command retains all 15 stages:
`b; rw; rf -m; st; b; rw; rw -z; rw -z; b -s; rf -m -z; st; rw -z; rw -z; b -s; st`.
The command aliases, script parser, interactive commands, cut-size default
(12), zero-gain option, and reconvergent-cut refactor mode are preserved.
Interactive input uses blocking `std::getline`; the original terminal history
and asynchronous keyboard scheduler are omitted to keep every mode serial.

Each original indexed kernel becomes a regular function executed by nested
CPU loops. Allocations and copies use malloc/free/memcpy; hash ownership and
reference updates are sequential. Scans, sorts, compaction, and zipped fields
are handled by the small standard-library helpers in `serial_ops.h`. Truth
tables, NPN classes and the entire 218008-integer rewrite library retain the
original integer widths and Boolean semantics. Refactor truth scratch storage
is allocated per cut, and both polarities are explicitly evaluated instead of
exchanging results between GPU lanes. Balance retains each logical index's
minstd_rand seed and Thrust 1.17.2's 24-round Feistel shuffle permutation.
The scalar permutation is adapted from the public
[Thrust implementation](https://github.com/NVIDIA/thrust/blob/1.17.2/thrust/system/detail/generic/shuffle.inl).

Timing remains the source's CPU `clock()` measurements around the same
algorithm and full-command regions, plus its detailed stage measurements.
Accelerator execution labels say Serial; GPU memory/stack diagnostics are
omitted where they have no host meaning. The original program does not print
a PASS/FAIL self-check; the independent checker prints its own validation
results outside benchmark timing. Sequential ownership and unspecified equal
sort keys may produce different optimized topologies from a GPU run, while
the ordered circuit interface and Boolean function remain the accuracy contract.

Sanitizers exposed original-source defects corrected in the host port:
constant/input reorder mapping, phase, deletion and fanin initialization;
Revert's one-past-the-logical-end guard; matching delete[] for a new[] mapping;
and the reconvergent refactor's assumption that all old gates have unique hash
keys. The latter now locates the actual sorted old/new node-ID boundary.

`make main-sanitize` builds every translation unit with ASan and UBSan.
The separate `smoke.aig` fixture comes from `smoke.v` and exercises all standard
stages, constant outputs, and both refactor modes. It is not the standard input.
To recreate that fixture with an independently installed Yosys:

```
yosys -p 'read_verilog smoke.v; hierarchy -top smoke; proc; flatten; techmap; aigmap; write_aiger smoke.aig'
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ./main-sanitize -c 'read smoke.aig; resyn2; write smoke-resyn2.aig'
python3 check_equivalence.py smoke.aig smoke-resyn2.aig
python3 check_equivalence.py --samples 8192 benchmarks/arithmetic/hyp.aig hyp_resyn2.aig
```

The checker independently decodes AIGER and interprets Boolean gates. It
exhaustively evaluates small circuits, and samples large circuits using seed
0, including all-zero/all-one assignments. Comparisons are exact: no numeric
tolerance is introduced or widened. ABC SAT equivalence checks pass both the
smoke and full standard hyp.aig circuit. The coordinator completed the full
standard proof with cec -n in31.98seconds; the initial five-minute attempt is
retained as historical timeout evidence. Native CUDA/OMP comparison is unavailable here (no nvcc or
NVIDIA device utility, and no logic-rewrite-omp source directory).

`lower_source.py` records the mechanical source translation and safety fixes;
it reads the CUDA files and applies changes only inside this serial directory
using apply_patch. The build uses the checked-in C++ files directly and needs
neither Python nor the reference directory. Original BSD, MIT, CLI and Apache
third-party attribution is retained in the included license/header files.
