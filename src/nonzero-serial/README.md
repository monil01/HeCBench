# Serial NonZero reference

```sh
make -C src/nonzero-serial
make -C src/nonzero-serial run    # ORIGINAL ./main 2048 2048 100
make -C src/nonzero-serial check
```

The full recipe is 2048 x 2048, 100 fresh-input iterations for each of I8,
I16, I32, FP32 and FP64, in **both** original outer groups: 1,000 physical
iterations and 4,194,304,000 accepted input values. No positive repetition cap
or cached production data/transform is used. The original lower-bound
normalization of nonpositive rows/columns/repetitions to 1 is retained; that is
not a cap on positive repetitions. Invalid integer syntax/overflow and shapes
beyond the original signed-int input-loop range are rejected.

Each type/group call newly constructs `std::mt19937(19937)` and
`std::uniform_int_distribution<int>(-1, 1)`. The generator continues through all
100 fresh arrays in that call. All-zero generated arrays are redrawn, as in the
source. Production continues to use the actual standard-library distribution,
not `rand()%3`, a lookup table or a custom replacement generator.

The distinct original stages are retained:

1. Separate sum of exact `NonZero<T>` boolean predicates (`a != (T)0`).
2. Stable flagged selection of the flat counting-index sequence into a prefix.
3. Original guarded, in-place `write_indices` dimension arithmetic, using all
   logical blocks and 256 lanes per block, producing separate row and column
   arrays in the original layout.

The CPU sum and stable selection are serial semantic equivalents of the opaque
CUB vendor operations, not purported emulations of CUB internal kernels.
[Current NVIDIA CCCL documentation](https://github.com/NVIDIA/cccl/blob/main/cub/cub/device/device_select.cuh)
documents preserved relative order for flagged selection. This source was
consulted on 2026-10-15; it is not a pinned original CUDA/CUB version, and no GPU
execution or measured GPU parity is claimed. Original `TensorDims`, `NonZero`,
`write_indices` and `nonzero` templates are retained; no new template framework
or library solver is introduced. See the complete original PyTorch `LICENSE`.

## Validation and full lossless actual-state evidence

`accuracy --fixtures` checks an independent fixed-width MT19937 recurrence
against the source library, known raw MT outputs, GCC 13's inspected Lemire
downscale/rejection boundaries, all 682 support masks for shapes through 3 x 3,
independent sparse row/column coordinates and conservation, 256-lane guards,
and all five original predicates (including signed zeros, infinities, NaNs and
subnormals where applicable). Initial host results: 106,469 checks, no failures.

The GCC 13.3 library used for evidence maps 32-bit draws by a 64-bit multiply
by 3, rejection when the low 32 bits are less than 1, and high 32 bits minus 1.
The independent implementation is validator-only. This distribution is
implementation-specific: do not assume another C++ library produces the same
input sequence. Integer/IEEE representations of -1, +0 and +1 are compared
exactly; no floating-point tolerance or precision change is involved.

Set `NONZERO_CAPTURE_DIR` to a **new empty directory** only for an authorized
run when no original standard is live or already recorded. Capture files use
exclusive creation. The full workload creates this lossless deduplicated form:

- All 100 actual I8 inputs from the first group, raw bytes in `input_NNN.bin`.
- All actual stable selected-flat prefixes from those iterations, raw signed
  int64 values in `flat_NNN.bin` (before in-place coordinate expansion).
- All 3,000 actual stage receipts in `stages.csv`, plus complete coverage totals.

Before deduplicating any later type/group, the observer bit-compares **every
actual typed input** to the canonical input's exact typed representation and
**every actual selected prefix** to its canonical actual prefix. Every actual
final row and column, including the first I8 group, is compared to coordinates
decoded from the actual selected prefix. A mismatch aborts; expected or
regenerated data is never substituted for actual capture. Thus all ten copies
can be reconstructed without storing their raw redundant arrays. Typical raw
canonical evidence is about 2.65 GB; even all-selected input would stay below
3.775 GB. No input/output value is sampled. The codec is host-ABI evidence, not
a portable interchange format; unselected output capacity is not an output.

Observer arrays are used **only** for validation/encoding; production never
reads them. Input observation is outside the count timer. Index timing sums
the real stable-selection and coordinate-kernel intervals, pausing for the
intermediate prefix observer; final observation is also outside timing. CPU
timings exclude observer/I/O/reference work and are not GPU timings. Original
native timing labels and ten PASS/FAIL outputs are preserved; any native FAIL
also gives a nonzero program exit.

`accuracy --full capture-directory` requires the original 2048²/100 shape and
validates every canonical input against both source standard RNG and independent
MT/distribution mathematics, every count/flat value against independent
row-major sparse enumeration, and the original coordinate body against those
mathematical coordinates. It also checks all 3,000 complete actual receipts and
the full lossless deduplication coverage across all five types and both groups.
`--capture directory` accepts bounded test shapes; it cannot certify a full run.
Bounded pipeline tests also exercise 101 repetitions and lower normalization,
and deliberately corrupted input, signed-zero bits, count, prefix and final
coordinates must each be rejected. ASan/UBSan covers both math fixtures and an
actual all-type/group capture pipeline. No measured GPU/internal-CUB claim.

```sh
cmake -S src/nonzero-serial -B /tmp/nonzero-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/nonzero-build
/tmp/nonzero-build/nonzero-accuracy --fixtures
```
