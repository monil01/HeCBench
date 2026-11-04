# Serial 512-point complex FFT reference

```sh
make -C src/fft-serial
make -C src/fft-serial run    # original ./main 3 100
make -C src/fft-serial check  # bounded FP64 source/math fixtures
```

The original standard uses 256 MiB, 16,777,216 complex FP64 values in 32,768
independent 512-point transforms. One forward/inverse pair performs the native
checks, followed by all 100 timed forward/inverse pairs, without resetting input
between pairs. Forward sign is negative and unnormalized; inverse sign is
positive and divides each component by 512. Each transform retains all 64
logical lanes, three original radix-8 butterflies, reversed register ordering,
integer-index symmetric twiddles and real/imaginary shared transposes at pitches 66 and 72.
Complete scalar lane phases implement the original publication/barriers. No
library FFT, new template framework, SIMD, threads, twiddle cache or cached
transform replaces production computation.

`SINGLE_PRECISION` and `UNROLL` retain their original meanings. Build another
configuration with `EXTRA_CFLAGS`, using a separate build directory or a clean
build when no frozen job exists. The default original Make workload is FP64;
both precisions and looped/unrolled twiddle spellings receive bounded validation.
Forward CPU `reference.h` retains its original template and phase order, with
the same disclosed twiddle correction applied to the validation model. `source_inverse.h` is validation-only: the same source
CPU phase ordering with the original inverse butterflies/sign/normalization,
not an independent mathematical oracle or production replacement.

Inputs remain `sinf(i / powf(10000, i % 768 / 384))` and the matching `cosf`,
duplicated into the second half. The exponent uses integer division (0 or 1).
Both FP32 and FP64 inputs originate from the original single-precision trig
functions. `srand(2)` is preserved, but the source makes no RNG draws. Selectors
0..3 request 1, 8, 96 and 256 MiB; pass count must be a positive integer.
Native `FFT PASS/FAIL`, `iFFT PASS/FAIL`, shape and timing text are retained.
The serial program also returns nonzero if a native check fails.

## Independent validation and known source limits

`accuracy --fixtures` checks every one of 512 impulse positions and 512 frequency
bins, both directions (including isolated inverse), eight dense direct-DFT
fixtures, Parseval energy, guarded multi-team operation and zero teams. It
requires exact source CPU component bits. Independent forward/inverse DFTs use
long-double dense sums of all 512 terms, not source butterflies or twiddles.
Analytic impulse/frequency identities and Parseval supply additional checks.
Only the validator precomputes the mathematical DFT coefficient matrix; no
production computation or repeated result is cached.

The original FP32 phase expressions generated angles near a full turn after
several float roundings. Their retained full frequency fixtures fail48 checks
at absolute1e-4, maximum1.61123025464e-4. An authorized repair now forms
roots from exact integer indices, quarter-turn sign/swap symmetry and a
same-type residual angle in[-pi/4,pi/4]. Axes and eighth turns use their exact
original symbolic forms. Float/double complex operations, butterfly order,
normalization and tolerances are unchanged; no production precision promotion
or twiddle cache is introduced. The matching correction in the original CPU
forward/inverse validation adapters is explicit, with raw old failures retained.
This certifies corrected source and independent DFT accuracy, not bit parity
with the original inaccurate phase expressions or accelerator scheduling.

All512 impulse positions,512 frequency bins, both directions, dense DFT and
guarded multi-team fixtures now pass4,234,250 checks per precision/UNROLL build.
FP32 maximum frequency error is3.0517578125e-5 at unchanged absolute1e-4;
FP64 retains absolute1e-6. Source components compare exact corrected-model
bits; independent dense DFT, analytic identities and Parseval remain separate.

Host-only CMake, standalone or as a subdirectory:

```sh
cmake -S src/fft-serial -B /tmp/fft-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/fft-build
/tmp/fft-build/fft-accuracy --fixtures
g++ -std=c++17 -O3 -DSINGLE_PRECISION src/fft-serial/accuracy.cpp -o /tmp/fft-float-accuracy
/tmp/fft-float-accuracy --fixtures  # intentional documented source-math exit1
```

## Full actual-state evidence

For a newly authorized full run only (never duplicate a live/recorded standard),
set `FFT_CAPTURE_DIR` to a new empty directory. Complete `input.bin`, `forward.bin`,
`inverse.bin` and `final.bin` states each contain 256 MiB for selector 3, totaling
1 GiB, without subsampling. Final state follows all 100 timed pairs. Capture
creation is exclusive and refuses to overwrite prior evidence. All capture I/O
is outside native timing. Files are host-ABI binary evidence, not a portable
interchange format. Intermediate overwritten timed-call arrays are not retained;
the full original computation still executes on every call.

`accuracy capture-directory` validates the full original selector3/100pass
contract for its compiled precision: every input bit, forward and inverse output
and final output component against the explicitly corrected original CPU phase algorithm (replaying
all 101 pairs per transform), every checked forward/inverse coefficient against
fresh independent dense DFTs, every final component against mathematical
roundtrip identity, and Parseval for every transform. No actual batch or DFT
term is sampled or omitted. The replay groups independent transforms without
changing any within-transform arithmetic. Full validation is separate from
native timing and native checks; a printed native PASS alone is insufficient.

The UT-Battelle license in `LICENSE` covers retained source-derived code and
must accompany redistribution. Original OMP/CUDA source was inspected read-only;
no accelerator was run and no measured GPU parity or performance claim is made.
