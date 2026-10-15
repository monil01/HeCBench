# Block-adjacent differences, serial host reference

Original standard remains **`make run` -> `./main 100000000 1000`**. All five
original BLOCK_THREADS64/128/256/512/1024 specializations and four items/lane
are retained. Each variant rounds requested length up to its full block of
4*BLOCK_THREADS, initializes every actual input to i%17 (no RNG/data files),
executes1000left correctness calls,1000right correctness calls, then times
1000pairs of left(input,output) followed by right(output,output). No extra
warmup guessed, no correctness repetitions removed, no fused production
composition, memoization, generic global-adjacent replacement or work cut.

For requested100million, rounded lengths are100000000,100000256,100000768,
100001792,100003840. There are20,000 actual kernel calls and2,000,026,624,000
coordinate visits including correctness work. Separate driver/kernel TUs
instantiate only the existing template sizes, no LTO, compiler vectorization
disabled; no authored SIMD, new template framework, threads or offload.

## Authoritative alias semantics

OMP's parallel in-place neighboring reads/writes race. A stripped ascending
serial right loop happens to produce the expected right difference but does
not establish literal GPU-race equivalence or alias-left correctness. We use
the clean CUDA/CUB path: four blocked private items/lane, publish neighbor
first/last items across all lanes, then alias-safe local arithmetic and global
stores. Left internal items compute descending and right ascending; block
first-left / last-right elements are copied unchanged. No carry between blocks.
No integer precision/tolerance upgrade; source native integer range is safe.

Primary matching API source inspected completely:
[NVIDIA CUB1.17.2 BlockAdjacentDifference](https://github.com/NVIDIA/cub/blob/1.17.2/cub/block/block_adjacent_difference.cuh).
The benchmark did not pin an installed CUB version; this is matching semantic
provenance, not a claimed original toolchain version or measured GPU run.
Original NVIDIA BSD license header is retained unchanged. No external CUB
dependency is needed to build/run the serial host translation.

The kernel API preserves original floor-block semantics for unrounded lengths:
only complete blocks processed; tail untouched. Main always rounds the entire
problem and initializes/processes all padded items (not zero-padding truncation).
Both exact input/output aliases are supported with block publication. Arbitrary
partially overlapping ranges are not a supported CUDA contract. Null/negative
launches, invalid CLI/rounding overflow and all array-allocation failures reject.

## Accuracy checks and evidence

`make check` exercises85cases across all5sizes: impulse/lane/block boundaries,
both aliases, zero/constant/negative inputs, padded/tail/canary shapes. Source
CPU controls use original host left/right expressions and CUDA's immutable
block snapshot for timed composition. They are separate from independent
integer matrix action: L=I-lower_shift, R=L^T. R*L is tridiagonal (diagonal2
except final1). Prefix reconstruction, telescoping sums and energy identity
x^T(RL)x=||Lx||^2 are exact. No tolerance applies to these integer checks.

Original full-array memcmp and10PASS/FAIL lines retained; failure now returns
nonzero. The original source did not validate timed final; optional full-state
validator checks every actual timed final element against both source and
independent composition. Setup/reference/evidence are outside original timing.

`ADJACENT_STATE_DIR` optional evidence footprint~6.4GB, not1000duplicates:

* For each size, complete actual left/right/timedfinal outputs bB-p1/2/3.bin.
* One complete largest actual initialized input b1024-p0.bin. Other inputs
  are exact prefixes: each native input is fully scanned against i%17 and
  recorded in input-B.json with actual word hash. Validator checks all prefix
  receipts against the canonical actual input. This is lossless deterministic
  input encoding, not a replacement benchmark input or a sampled check.
* Native source reference arrays are identical to saved correctness outputs
  by original full memcmp; de-duplicate those files. On mismatch, separate
  source reference p11/p12 evidence is saved for diagnosis.

Each raw frame header is eight uint32 words magic0x41444a31/version1/phase/
blockthreads/requested/rounded/repeat/intbytes4, followed by every int32 word.
No enabled evidence means no I/O. Write/open/close failures return nonzero.
Native timing labels and all1000loops remain unchanged. Check snapshots after
completion, not while files are being produced:

```
make -C src/adjacent-serial main accuracy check
python3 src/adjacent-serial/check/gates.py .porting-state/porting_logs/adjacent-serial/root-gates
src/adjacent-serial/accuracy .porting-state/porting_logs/adjacent-serial/standard-state 100000000 1000
```

Standalone host CMake builds the same targets and CTest fixtures. Gate harness
covers ASan/UBSan/leaks,15array-new failure slots, invalid CLI/kernel launches,
I/O errors, bad schema/input/left/right/final/trailing/truncated/receipt files.
Test-only fault wrappers are not linked into default main. The one-shot
foreground check/run_standard.py freezes production/control/default-binary/
source references, runs original Make once and records actual standard,
source-math, validation and frozen-hash exits. No pass before all actual gates
close. Root reviews/stages/commits; no physical accelerator run is claimed.
