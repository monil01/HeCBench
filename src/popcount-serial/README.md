# Serial population count

`make run` executes the ORIGINAL16777216 unsigned64-bit words and1000physical
calls for EACH of six methods (100663296000 word evaluations), not the old
serial1024-word/two-call shortcut. No input dataset is needed. Input retains
1024-byte posix alignment, srand2, and two original rand draws per word,
high31bits shifted32 then low31bits. This source contract needs LP64/8-bit bytes/
32-bit int, checked explicitly; it is not a claim of portable libc RNG bits.

All six source arithmetic bodies are retained: wide shift/add folds; byte
counts and modular multiply; clear-lowest-set-bit loop;64-step bitshift loop;
original256-byte lookup; and the ORIGINAL compiler popcountll builtin. No new
SIMD intrinsic is authored and no method is replaced with a generic solver or
another method. Unsigned64 arithmetic wraps exactly as in the source. Char
counters stay in0..64. The original builtin is not an accelerator dependency.

Separate kernel translation unit/no LTO retains all6000 external physicalcalls
inside the source timing loops. No cached output, combined repetitions, hidden
warmup, dataset cut or authored parallel execution is introduced. Existing
timing lines and six Success/Fail verdicts are retained; Fail now returns
nonzero. Standalone host CMake replaces the unsupported parentMODELserial macro.
Strict CLI/posix allocation/state-I/O failure guards are added.

`make check` uses272276 controlled words and5908727 checks: exhaustive16-bit
patterns shifted into all four quarters, bit63/all64, complements and exact
binomial weight sum, canaries/tails0/1/2/255/256/257/513, original CPU reference
and independent base16 digit Hamming mathematics. One million raw glibc seed2
draws are independently checked with the additive31-word recurrence. Integer
results compare exactly; there is no tolerance or floating-point approximation.

Optional `POPCOUNT_STATE_DIR` (existing directory) captures input and each
actual final method output outside all timed intervals, about537MB at full
shape. `./accuracy --check-dir DIR LENGTH REPEAT` checks exact headers/lengths,
ALL actual source RNG words and all six output arrays against both literal
source CPU reference and independent digit mathematics. Full1000-call native
work is not replaced by this once-per-final-field correctness replay.

Sanitizers cover exhaustive fixtures and all original16777216 words withONE
physical call per method plus every captured field; this is NOT a1000-call
sanitizer claim. CMake/CTest and bounded native3/source-state runs cover all
six methods. No GPU execution or measured GPU timing/parity is claimed; CUDA
and OMP sources are read-only semantic references.
