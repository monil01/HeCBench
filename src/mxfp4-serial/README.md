Serial reference for mxfp4
==========================

The CUDA source (`../mxfp4-cuda/main.cu`, `common.h`, `verify.h`) is the
authority. This program uses plain host C++17 and 16-bit integer storage for
FP16 and BF16, with software round-to-nearest-even conversion. A sequential
maximum over each 32-element group replaces the warp XOR reduction. The
maximum rounding, E8M0 exponent selection, normalization, E2M1 bit rounding,
and rescaling remain explicit. The initialized groups always have magnitude
maximum 6 and scale 1. Each repetition computes every group and element;
unity-scale division/multiplication is exact and omitted. No initialization,
allocation or verification is in the steady-clock timed region.

Initialization preserves the source literals, `srand(123)`, all `rand()` calls
and ordering, including the +/-6 sentinel. As in CUDA, C-library random
sequences can differ across operating systems. Verification preserves all
source branch conditions, comparisons, and the fallback absolute tolerance
1e-3. Normal stdout has the two source dtype labels, two bandwidth/timing
lines and two PASS/FAIL lines. Failures additionally return nonzero.

Commands:

* `make`: build with the host compiler.
* `make run`: unchanged standard arguments `536870912 100`.
* `make smoke`: separately bounded `65536 3`; not standard-run completion.
* `make check`: independent accuracy checks.
* `python3 verify_cross.py`: read-only attempt against an existing CUDA
  binary using the repository verifier's runtime environment and comparison
  rules; exit 2 means comparison is unavailable, not passing.

`benchmarks.yaml` has no mxfp4 test metadata. The standard arguments are
therefore taken from the CUDA Makefile. Arbitrary positive element counts
divisible by 64 and positive repeats are accepted without shrinking them.
Malformed counts, nonmultiples of 64, allocation failure, and self-check
failure return nonzero; the original CUDA program could continue with
uninitialized output on these invalid inputs.

The accuracy oracle enumerates nearest E2M1 values mathematically with even
encoding tie breaks. It checks all 128,768 finite FP16/BF16 encodings,
independent storage decoding, exact conversion roundtrips, signed zeros,
saturation, literal conversion bits, and 42 scale/group cases across the two
formats. This is distinct from the translated kernel and source self-check.
Exceptional NaN/infinite or all-zero custom groups are outside the benchmark
input contract; CUDA's invalid log2-to-integer behavior on these groups is
not a promised API.

Validation status and complete commands/log paths are in `manifest.json`
and `.porting-state/porting_logs/mxfp4-serial/context_checkpoint_01.md`.
