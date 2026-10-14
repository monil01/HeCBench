# AdamW serial reference

`make run` restores the original OMP/CUDA `./main 1000000 100` contract.
The default is the full 4-bit workflow: two FP32 parameters per packed byte,
64-byte blocks, `mt19937(19937)`, original random draw order, bias correction,
decoupled decay, unpack/dequantize, two moment updates, parameter updates,
block scale reduction, normalization, midpoint search, repacking and state
persistence. There are 100 validation steps then 100 timed steps, continuing
the same state while the correction step counter restarts at one. Neither
phase is skipped or substituted by an unquantized optimizer.

The original untimed stdout is retained, with source absolute `1e-3`
tolerance. Validation checks parameters, scales, and packed moment bytes;
the timed continuation is independently checked afterwards outside timing.
Nonfinite results and mismatches return nonzero rather than allowing NaNs
to disappear in a maximum-error reduction.

Additional full-precision modes are explicit:

```sh
./main --variant full 1000000 100 5
./main --variant full-julia 1000000 100 5
./main --variant full-step 1000000 100
make run-full
make smoke
```

`full` retains the Rust/Mojo/former-serial FP32 equations, n parameters,
initial p=0.5/m=v=0, gradient `(i%7)*0.01`, and persistent state through five
repeats. Bias-correction numbering restarts each repeat. `full-julia` shifts
the gradient pattern to `(i+1)%7`, preserving Julia's one-based fixture.
The legacy three-number CLI selects `full`. `full-step` implements the
unquantized step-form equations also used by Triton: 2*n FP32 parameters,
zero initial moments, validation then timed continuation. Its p/g input
uses the original C++ source draw sequence; GPU Torch RNG/host-double
correction instruction parity is not claimed. These modes supplement the
complete packed standard, rather than replacing it.

Production arithmetic is FP32; no GPU runtime, explicit SIMD, concurrency,
fast-math or widened production intermediates. Source float `pow`/`sqrt`
and parenthesization are retained; repeat-loop bias constants are cached
without dropping any optimizer updates. Contraction is disabled to retain
the scalar OMP-host arithmetic ordering, with no claim of bitwise CUDA FMA
trajectory equivalence. Standard comparison against existing OMP native
execution matches its untimed output exactly.

## Literal source behavior and portability

- The variables called absmax take a **signed** maximum starting at zero,
  not maximum absolute magnitude. This is preserved.
- Right-side codes are masked with `0xf0` without shifting left. Thus the
  source clears the high nibble after every update. It is deliberately
  preserved even though it differs from intended conventional 4-bit packing.
  Both right-side parameter updates and their scale-reduction contribution
  still execute. The independent checker tests this behavior explicitly.
- Source random float-to-int8 initialization can overflow signed int8.
  Conversion through integer then uint8 preserves the intended packed bits
  without undefined float narrowing; subsequent unsigned extraction yields
  the same nibbles as the source signed shifts and masks.
- OMP's valid-lane tail loops define partial-block behavior. CUDA places
  collective/barrier work inside a valid-thread branch and is not a sound
  oracle for partial blocks. The standard n=1,000,000 has no partial block.
- Source binary search indexes midpoint[-1] for NaN normalization (e.g.
  zero moment and zero scale). Such source-undefined input fails explicitly;
  no invented scale, epsilon, quantization code or tolerance hides it.
- Ordinary scalar indexing replaces float2 reinterpretation and device
  storage; the unused r allocation contributes no additional random draws
  or results and is omitted. All meaningful data and draw order are retained.

## Independent validation

The native packed oracle uses an expanded scalar block layout, a uniform
variance-codebook formula and a **linear** midpoint scan, without calling
production updates or quantization. It checks every parameter/scale/byte at
full size. Full-precision native validation uses closed-form constant-gradient
moment powers in double as an oracle, not another execution of production;
every output is checked, with seven-class reuse only for the seven-class
deterministic fixture. Oracle precision never changes production arithmetic.

`make smoke` builds `accuracy.cpp`, which calls only production kernels as
the actual system under test. `check.py` independently calculates expected
values with Python scalar equations and its own midpoint scan. It checks
all state on sizes 1,2,63,64,65,129, nonzero initial moments, asymmetric and
negative gradients, persistent repeats/time resets, block tails, exact
packed bytes, and 90 midpoint/adjacent-float decisions. The original absolute
`1e-3` tolerance is retained; there is no production-twice oracle. Source
provenance and full native/math/CMake/sanitizer logs are recorded under
`.porting-state/porting_logs/adamw-serial/`.

Make/CMake compile `main.cpp`. `main.c` is a C++-only forwarding entry for
the old filename; it contains no simplified optimizer or circular check.
Translated source license is retained in `LICENSE`.
