# Serial XSBench

`make run` preserves XSBench v19's large event-based problem: 355 nuclides,
11,303 grid points per nuclide, 17 million events and ten complete repetitions.
The default unionized grid, original source RNG/initialization, material data,
double-precision interpolation and five-channel weighted sums are unchanged.
Each repetition recomputes every event; there is no result cache.

The original material sampler's unusual cumulative rule is preserved, not
replaced with normalized sampling. Native source verification recomputes the
lookup checksum on the CPU. In addition, the port was checked with an independent
per-nuclide search and widened interpolation for every final event classification.
No GPU execution or bitwise GPU arithmetic parity is claimed.

All three grid modes remain available. The legacy binary raw-structure/six-array
schema is preserved with checked read/write, shape, index and finite-data guards.
Checked allocations, final frees, valid index-domain/iteration checks and defined
timing-stat conversions replace unsafe failure paths. Default material-size text
does not allocate a leaked string. Concrete pointer interfaces replace inherited
templates; the active build requires no MPI, offload or accelerator toolchain.

`XSBENCH_SERIAL_DUMP=/absolute/path` optionally writes the final per-event integer
classification array outside timing. It does not alter initialization or skip
repetitions. Timing uses a monotonic clock and a serial label. The main workload
needs roughly 5.6 GiB RAM and can take over twelve minutes on one CPU core.
Source helpers derive from the existing OMP/CUDA XSBench implementations; no
new physical-data or cross-platform RNG equivalence is asserted.
