# BGMV serial

This port follows the original OpenMP driver and kernels. `make run` preserves
all six original recipes: shrink at T=1 and T=512 with and without `--vectorize`,
then expand at T=1 and T=512. H=4096, R=16, NL=4, repeat=200. Each case performs
one warmup and 200 timed physical calls for each block size 32,64,128,256,512,1024:
1,206 calls/case, 7,236 total. No dot, transform or result is cached.

The source OMP launcher **ignores `--vectorize`** for shrink, and expand has no
vector-specific kernel. CUDA has a distinct eight-half unpacked shrink variant;
its two additional vectorized-expand recipes are aliases of ordinary expand.
Those sources were inspected, but this OMP-derived port does not invent a new
CUDA/CUB implementation or claim GPU bit parity. Both flag spellings remain
accepted. Manual vector source inspection does not imply SIMD in this port.

Shrink reads FP16 input and weights, forms FP32 products/worker partial sums and
updates FP32 output with `+= scaling*sum` on every call. Expand reads FP32 input
and FP16 weights, accumulates in FP32 and rounds each output to FP16, adding the
previous FP16 output when `--add_to_output` is requested. Standard expand is
overwrite, not accumulation. All six block sizes retain every logical worker,
including empty contributors, publication and reduction phases. OMP leaves its
partition and reduction order unspecified; the serial choice is contiguous
balanced static worker ranges and an adjacent-pair FP32 tree. It is not a claim
about a vendor's reduction internals. There is no FP64 production upgrade.

Original initialization is unchanged: `std::mt19937(19937)`, per-token uniform
integer adapter indices first, then all FP32 uniform[-1,1) inputs and weights,
including all unused adapters' draws, then half conversion. The standalone
`config.h` and `reference.h` are authentic source copies; `half.h` retains the
original OMP `_Float16` type and requires a supporting host compiler. No sibling
include path, accelerator headers, GPU runtime, SIMD or threads are required.

The original FP32 oracle uses **unquantized** data. Production inputs/stores
have the original FP16 rounding, so source-oracle differences are expected,
not bit-exact precision equivalence. Warmup uses the unchanged strict maximum
absolute error `< 0.1`. Full-shape preflight checked every warmup field for all
36 configurations; maximum error was 0.020254612. Native FAIL now also produces
a failing exit status (original printed FAIL but returned zero). Invalid sizes,
nonpositive repetitions, nonfinite scaling and source signed-int index overflow
are rejected before allocations. Valid-source arithmetic and defaults remain.

```sh
make all accuracy
./accuracy --fixtures
./accuracy --preflight           # original-size warmups + exact evidence forecast
make run                        # full original six-case standard; can be long
cmake -S . -B /tmp/bgmv-build
cmake --build /tmp/bgmv-build
/tmp/bgmv-build/bgmv-accuracy --fixtures
g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer \
  accuracy.cpp -o /tmp/bgmv-sanitize
/tmp/bgmv-sanitize --fixtures
```

Optional `BGMV_CAPTURE=/absolute/new/file ./main <original arguments>` exclusively
creates actual-field evidence. It retains every input, weight, quantized half,
adapter index, original FP32 oracle field and the complete final actual MT state.
Every changing shrink warmup/timed output is stored raw. Overwrite-expand stores
each actual block-size warmup, then bit-compares every timed output in full
before lossless encoding. This observer never feeds production computations.
All six standard captures total exactly 147,955,973 bytes with the inspected
GCC13/libstdc++ MT serialization, comfortably within a 500 MB artifact budget.
Oversized optional capture forecasts are rejected, not silently sampled; ordinary
uncaptured supported workloads still execute. No duplicate captures are needed.

```sh
./accuracy --validate /absolute/path/to/actual-standard-case.bin
```

For the 30-second reduced-input campaign, `--validate-reduced FILE` accepts
source-valid positive dimensions/repetitions while retaining the same exact
source replay, independent dot/rounding bounds, RNG checks and strict native
warmup threshold. `--validate` still requires the original full dimensions
and200repetitions. Reduced checks derive the complete six-block physical-frame
count from the recorded repeat; they never drop frames or widen tolerances.
For example, capture `--op bgmv_shrink --tokens 5 --hidden 17 --rank 3
--loras 4 --repeat 2` into a new `BGMV_CAPTURE` file, then use the reduced
validator. Both operations and both shrink flag spellings should be covered.

Full validation checks every captured original FP32 oracle bit, separately
replays quantized source worker/update arithmetic against every actual output
state, and independently derives long-double quantized and ideal unquantized
dot operators. Per-value FP32 reduction/update and binary16 rounding bounds
are derived from operation counts and round-nearest/even; these bounds do not
replace or relax the source's native threshold. Timed accumulated shrink can
have larger unquantized-oracle error than a single warmup: quantization and
repeated FP32 updates are reported separately, not hidden by a tolerance change.
Independent MT recurrence/distribution checks cover all actual draws/unused
weights and the entire final state. Half tests cover all 65,536 patterns,
190,458 signed midpoint/neighbor cases, subnormals, zero and overflow. NaN
classification, not arbitrary NaN payload parity, is tested. Controlled exact
adapter/zero/odd-width/negative-scale/guard fixtures and fractional source/math
fixtures retain 200 physical add/update calls; sanitizer work is bounded fixtures,
not a claim of sanitizing the entire full standard.

Capture observation is outside each physical-call timing interval. Source
latency/bandwidth expressions retain their FP32 conversion; split CPU clock
intervals and observer cache effects are not comparable GPU timings. Captures
use native-endian IEEE binary16/binary32 and host MT text serialization; numerical
context is GCC13/libstdc++, default non-fast-math and FE_TONEAREST, not a promise
of bit-identical reduction ordering on other toolchains. No measured GPU parity.

Modified 2026-10-15 from `bgmv-omp` and read-only `bgmv-cuda` references. The
repository BSD 3-Clause license is reproduced in `LICENSE`.
