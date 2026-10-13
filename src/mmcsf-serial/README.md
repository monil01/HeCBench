Plain serial CPU translation of the checked-in MM-CSF CUDA benchmark.
Build with `make`; `make run` preserves the original unseeded tensor generator,
4096 x 4096 x 4096 x 512 dimensions, 2% per-mode rates, rank 32, fiber
threshold 128, four work partitions, and one all-mode sweep. `make test`
uses the original 3D toy tensor. No GPU, Boost, OpenMP, or thread library is needed.

The implementation retains dimension ordering, COO sorting, all-mode CSF
construction, slice/fiber reuse statistics and decrement decisions, the
source's unconditional mode-2 partition override, partition population,
tiled CSF/fiber splitting and parent maps, all mode contractions, factor
resets, resource counts, optional output, and independent COO correctness.
The original output file contains the reset mode-0 factors; stdout and
the correctness check show the final mode. This behavior is retained.

Floats and the source's absolute 0.1 correctness tolerance are preserved.
Kernel workId striding and slice fiber grouping are serial loops. Sorting
is stable and sequential; GPU atomic order is replaced by deterministic
updates. Each rank has its own accumulator, avoiding the source kernel's
shared temporary across ranks greater than 32. Checked input parsing,
bounded matrix previews, valid terminal CSF pointers, RAII storage, and
map-based reuse lookups replace unsafe source indexing and allocations.
Non-power-of-two work/fiber counts are rejected because the source uses
power-of-two bit shifts. Timing labels identify CPU execution.

Set `MMCSF_VERIFY_ALL=1` to check every mode using the independent COO
equation. Optionally set `MMCSF_AUDIT_DUMP=/absolute/path` to dump full
precision results for all modes after timing. Audit mode captures each
mode's output before its reset, so its timing includes those copies;
ordinary runs preserve the computation-only timed region.

The generator intentionally has no fixed seed, matching the source. Keep
an existing `output.tns` to reproduce a particular standard input.
