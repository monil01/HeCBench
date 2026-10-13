Plain serial CPU logic re-simulation

Build with `make`; run the original standard workload with `make run`.
The five arguments remain intermediate netlist, input VCD, dump-on time in ps,
dump-off time in ps, and output SAIF. The standard dump interval remains
0 through 2972036001 ps. There is no repeat parameter or random initialization.
The standard input files are used read-only from ../logic-resim-cuda/Simulation/toy.

The CUDA source supplies the parsers, four-state truth-table semantics,
per-input twelve-entry delay tables, block ordering, waveform lifetime handling,
and SAIF printer. Both its batched and later CPU simulation stages are executed
sequentially here. The original SAIF formatting and per-batch timing label are
retained. Setup, waveform parsing and SAIF generation remain outside the timed
simulation region. Vector storage replaces device memory and the original
delay-memory allocator; no GPU API, threads, OpenMP or SIMD intrinsics are used.

The packed truth cache is zero-initialized before inserting values. Padding
gate IDs are checked before indexing the function-input-count table. Input
files have an explicit terminating zero instead of relying on mmap padding;
all allocated netlist, gate and waveform objects are released on normal exit.
These remove undefined source behavior without changing valid simulation math.

A batch output can contain at most one event per input event plus initialization
and the terminal sentinel. The original parser allocates the sum of all input
history lengths plus two entries, so its GPU overflow retry is unreachable
for valid histories. The serial implementation uses that same capacity and
retains the original loop-count output (two for one completed pass).
Every valid history starts at zero, so the GPU overflow-continuation path
does not apply. Delay indices retain the source domain of 0/1/X output edges;
Z input values are supported by the supplied truth tables.

Independent accuracy checking:

```sh
make check_accuracy
./check_accuracy ../logic-resim-cuda/Simulation/toy/intermediate.file \
  ../logic-resim-cuda/Simulation/toy/NV_NVDLA_partition_o_dc_24x33x55_5x5x55x25_int8_input.vcd \
  0 2972036001 toy-result.saif
./main smoke/intermediate.file smoke/input.vcd 0 50 smoke-result.saif
./check_accuracy smoke/intermediate.file smoke/input.vcd 0 50 smoke-result.saif
```

The checker links no production code. It parses with C++ streams, evaluates
text truth tables with a priority queue of input events, and integrates clipped
intervals directly. Every net's T0/T1/TX is compared exactly; no tolerance is
needed or widened. The separate smoke fixture includes two-input AND followed
by a CPU-stage inverter, bus declarations, short pulses, X/Z inputs and clipped
dump-window validation. Its fixed 10000-slot blocks mirror the original format;
it never substitutes for the standard dataset.

Full standard validation covers 140371 nets and 101848 gates, including
85402 batched gates and 16446 CPU-stage gates. ASan/UBSan with leak detection
also passes the full workload and the separate smoke workload.
CUDA execution comparison is unavailable on this host (no nvcc or CUDA device);
there is no logic-resim-omp source. Original GPU sources were inspected read-only
and the repository cross-model verifier was not run because it may clean them.
Detailed evidence and the checkpoint are in
.porting-state/porting_logs/logic-resim-serial at the repository root.
