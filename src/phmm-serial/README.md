# PHMM serial reference

Host-only translation of the MIT-licensed `phmm-omp` driver and OMP/CUDA
kernel. Build with `make`; the original standard is **`make run`**, i.e.
`./main 1000`. There are 11 x 40 cells, four logical teams, two active states,
FP64 arrays, and 440,000 physical kernel calls. No external data is required.
`make check` runs focused source-arithmetic and independently derived operator
fixtures, not another full standard. CMake provides the same two executables.

## Source contract, including undefined-source policies

This is not a conventional normalized pair-HMM recurrence. The original
driver swaps **entire buffers after every cell**, never resets them between
repetitions, uses random unnormalized coefficients, and never calls `j=0`.
The original checksum traverses allocation A. The serial program preserves
these operations, the 1,000 physical repetitions, the original seed 123 and
interleaved initialization, output labels, and kernel-only timed region.

The source left allocation B entirely uninitialized. This port defines B as
zero exactly once (`calloc`), without RNG draws, copying A, or refreshing it
later. This is an explicit portability policy, not a claim of equality to
arbitrary uninitialized GPU/host memory. The source CPU control applies the
same policy. First-column fixtures retain the source's unusual `e[0]` read:
each team initializes only its own shared row, and unwritten rows are defined
as zero. Thus the `i=1,j=0` result is zero in teams 1..3. The native standard
never executes this branch. `i=0` is rejected because the source would prefetch
transitions at -1. Invalid CLI, null buffers, exact input/output aliasing,
allocation and optional state-I/O failures are rejected.

Each team publishes both lanes' emissions, neighbor values, and partial
products before consumption. Both lanes' identical stores to both target
states are retained in source order (a source CUDA duplicate-store race with
identical values, not an inter-team reduction). Ordinary compilers may coalesce
identical stores. No threads, authored SIMD, new templates, normalization,
memoization, or reduced-work production paths are present. Separate kernel
translation units and no LTO preserve the actual per-cell calls. FP64 product
and left-fold summation order are literal; contraction is disabled to make the
scalar source operation sequence reproducible, not to change precision.

## Accuracy evidence and focused checks

`check/accuracy.cpp` has two distinct controls:

* `source_cell`: manual CPU adaptation of original OMP/CUDA arithmetic with
  source publication boundaries; replay executes all requested repetitions.
  It checks **every value of A and B bit-for-bit**, not just the checksum.
* `operator_cell`: an independently constructed extended-precision sparse
  linear map, summing eight coefficient-weighted coordinates per output.
  It multiplies coefficients first, unlike production. It verifies all A/B
  values, known basis actions, identity-edge paths, zero/unity maps, boundaries,
  880 complete-array cell prefixes, and fixed-point behavior. A stricter
  `1e-12 * max(1,abs(expected))` diagnostic gate is used, within the runbook's
  otherwise applicable `1e-3` bound; no native tolerance is replaced.

The independent RNG uses integer `16807*x mod 2147483647`, not `<random>`.
For the GCC 13.3 libstdc++ source stream, it reconstructs all 8,200 uniform
doubles (16,400 raw draws), including unused transition coefficients, and
compares all initial fields bitwise. Other standard-library engines are
implementation-defined and require a separately audited stream mapping.

Optional `PHMM_STATE_DIR` captures before/after frames outside timing. Each is
97,128 bytes: ten uint32 words (magic `0x50484d31`, version, phase, repeat,
11,40,4,3,8,current-buffer-index) followed by FP64 A3936, B3936, emissions3936,
transitions288, likelihood32, start8. Current buffer is A after each even-sized
sweep. The source control does **not** exploit the fixed point: it executes
all repetitions. The independent wide oracle uses one full causal sweep;
prefix tests and repeated source sweeps separately establish the fixed point.

```sh
make -C src/phmm-serial main accuracy check
python3 src/phmm-serial/check/gates.py .porting-state/porting_logs/phmm-serial/root-check
# For existing standard evidence, without another native run:
src/phmm-serial/accuracy .porting-state/porting_logs/phmm-serial/standard-state 1000
```

The gate harness covers ASan/UBSan/leaks, CLI/kernel guards, all six allocation
failures, open/path/write/close/device-full failures, CMake, and deliberately
corrupted verifier inputs. `check/faults.cpp` is linked only into a test binary.
The one-shot `check/run_standard.py` freezes source/control/binary/reference
hashes, runs the actual original Make target, retains actual process exits,
validates snapshots/checksum and creates private receipts. It refuses a second
launch into an existing standard receipt directory. There is no invented
native PASS message: original stdout contains timing and checksum only.
