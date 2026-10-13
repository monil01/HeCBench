matrixT serial reference
========================

Plain C++17 translation of `../matrixT-cuda/main.cu`. It retains all nine
operations and their labels/order: ordinary copy, tile-buffer copy,
coarse-grained and fine-grained partial transposes, naive transpose,
coalesced transpose, padded-tile transpose, XOR-swizzled transpose, and
diagonally scheduled transpose. GPU block/thread coordinates become simple
loops; a complete tile-load phase precedes its store phase. Tiles remain
16x16, with stride 17 where the CUDA kernel pads shared storage. No threads,
OpenMP, accelerator runtime, or intrinsics are required.

The coarse partial operation swaps tile coordinates but retains local
coordinates. Fine swaps local coordinates but retains tile coordinates.
They are not full transposes. The production implementation preserves these
operations, including tile padding, XOR addressing and diagonal scheduling.
The source driver compares each partial kernel's output to itself, bypassing
accuracy checks. This serial driver instead uses independently derived
destination-to-source maps for those two kernels. Copies and full transposes
retain the source reference and absolute tolerance 0.01. Output lines stay
compatible; failed checks return nonzero, and nonfinite output is rejected.

Input is `float(i)` at each linear index, exactly as in CUDA (no RNG).
Beyond 2^24 this intentionally has binary32 rounding rather than distinct
integer values. Copies/permutations perform no numerical arithmetic on
inputs and preserve their storage bits. Standard source indices fit signed
32 bits; unsupported larger element counts are rejected explicitly.

Build/run commands:

* `make`: host build.
* `make run`: unchanged `./main 16384 16384 200`.
* `./main <row_dim_size> <col_dim_size> <repeat>`: square dimensions must
  be positive multiples of 16; positive repeats are honored without a cap.
* `make smoke`: separately bounded `128 128 3`, not standard completion.
* `make check`: independent bit-exact accuracy checks.
* `python3 verify_cross.py`: identical bounded `128 128 3` for the existing
  serial/CUDA binaries; no build/clean of the sibling or shared DB/log writes.
  Exit 2 reports execution/comparison unavailable, not passing.

Timing uses actual steady-clock elapsed duration divided by repeats. Every
kernel visits the full matrix on each repeat. Allocation, initialization,
gold-reference generation and verification are excluded, matching CUDA's
kernel-only timing. There is no untimed warmup in the source or serial port.
The source help formatting and missing-argument exit 0 are retained.
Malformed/nonpositive/overflow values return 1; original square/tile error
messages are preserved.

Independent accuracy checks cover all nine kernels for sizes 16,32,48,64,128
with two fixtures: source initialization and deterministic nonuniform float
bit patterns including signed zeros, subnormals, infinities and NaN payloads.
An inverse coordinate oracle derives expected outputs independently of the
tile-load/store kernels and checks that mappings are bijections. Tests also
check canaries, unchanged inputs, hand-derived partial-transpose coordinates,
and binary32 rounding around 2^24. This totals 90 kernel/fixture cases and
433152 bit-exact output checks. No expected result comes from a second call
to a production implementation. See manifest.json and the per-benchmark
checkpoint for actual standard-run and cross-model verification evidence.

Source attribution/EULA notice is retained in NOTICE.
