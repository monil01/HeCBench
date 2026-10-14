# Serial FPC compression-size benchmark

`make run` retains original OMP/CUDA `./main 256 100`: seed 2, 67,108,864
`rand()` draws, the original oversized 67,108,864-byte initialization, packing
ONLY the first 16,777,216 bytes into 4,194,304 LP64 words, 16,384 logical teams
of 256 lanes, one warmup and 100 timed invocations of EACH original kernel.
This is compression **size**, not an encoder; no compressed stream is invented.

`fpc` retains the seven-branch first-match chain. `fpc2` evaluates all seven
source masks/sizes then selects the first match. Team initialization is moved
before all lane contributions (first barrier); ascending lane order replaces
unsigned atomic adds; the complete subtotal is published after all lanes (second
barrier). Unsigned32 sums retain exact modulo-2^32 behavior. Inputs are read-only.
The CPU checker is the original `FPCCompress`, not either production kernel.

## Explicit source semantics and limits

- This is the original LP64 host contract: 64-bit `unsigned long`, 32-bit
  `int/unsigned`, 8-bit bytes. Static assertions prevent accidental word changes.
- GCC's original unsigned-long-to-int conversions retain the low32 signed
  two's-complement interpretation on this target. The signed magnitude operation
  is defined using unsigned arithmetic, including INT_MIN. Zero is tested at full
  ulong width; other pattern predicates intentionally inspect the original fields.
- **Do not sign-extend the masked halves in pattern 101.** Both 16-bit masks are
  positive ints in the source; patterns are not textbook signed-short FPC.
- Original `0xFF << (rand()%256)` is undefined C++. We explicitly choose the
  audited original x86-64 OMP host codegen: shift a uint32 `0xFF` by the low five
  bits of the draw residue, then store its low byte. The original expression
  compiles to `shl %cl,%eax`; the native test checks all 256 residues and every
  actual standard byte. This is a documented source ambiguity, **not** a claim
  that all compilers or CUDA devices give that result. No RNG draws are removed.
- Valid CLI sizes are positive even work-group sizes whose cube fits unsigned32;
  this ensures four-byte packing and exact full teams. Odd shapes, malformed,
  nonpositive/overflow sizes/repeats and allocations/evidence failures fail closed.
  No artificial workload cap is introduced. Original undefined tail cases are
  rejected rather than dropped or padded in production. Standard is unchanged.
- `FPC_EVIDENCE_DIR` optionally saves all initialized bytes, actual packed words,
  and counts outside the timed loops. The directory must already exist.

## Reproducible checks

`verify.cpp` reads the untouched OMP source in a test-only namespace, comparing
its CPU checker and every pattern helper to independent base-256/magnitude
mathematics. Unused OMP driver functions are linker-discarded, without OpenMP
runtime linkage. Fixtures cover all uint16 axes, negative low32, LP64 upper
bits, repeated bytes, boundaries, a separate deterministic wide-word sequence,
overlapping first matches, every mask's non-clearing behavior, packing and four
team shapes. The saved-standard validator independently checks all actual words,
all RNG bytes, packing, pattern histogram, and exact source CPU total.

```
g++ -std=c++17 -O3 -fno-tree-vectorize -fno-tree-slp-vectorize \
  -ffunction-sections -fdata-sections -Wno-unknown-pragmas verify.cpp \
  -Wl,--gc-sections -o verify
./verify [absolute-standard-evidence-directory]
python3 check.py cli ./main
python3 check.py standard /absolute-standard-evidence-directory
```

For sanitizers define `FPC_SANITIZED` to exclude ONLY the intentionally undefined
original shift witness, not any production code or mathematical fixtures. All
production shifts and all other tested source CPU predicates are sanitized.
Private logs record exact native/CMake/SAN commands, real exits, hashes and runtime.
