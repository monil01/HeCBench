# Black-Scholes serial reference

Build and run the original workload:

```sh
make -C src/black-scholes-serial
make -C src/black-scholes-serial run
```

`./main 100` evaluates all 50,000,000 options in each of 100 physical passes
(5,000,000,000 option evaluations), then evaluates all options once using the
original CPU implementation. The original 37 literal settings repeat by index;
there is no random generator, external input, double-pricing variant, or seed.
All original FP32 fields, error-function coefficients, operations (including
source double-literal promotions), and final FP32 left-fold sums are preserved.
No repeated result is cached. The unused header sample constant is not the
driver's actual 50-million-option workload.

The serial loop is the OpenMP loop with its two offload pragmas removed.
The CUDA implementation was inspected too; its log/literal expressions are not
all spelled identically to OpenMP. No GPU was run and measured GPU parity is
not claimed. Legacy `GPU` output labels and the speedup ratio are retained for
benchmark parser compatibility: both paths now execute on the CPU. Kernel and
CPU timing exclude initialization, captures and validation. Timing is not an
accelerator comparison. The 50-million-term FP32 sum has substantial rounding
loss and is not a substitute for checking each individual price.

## Verification

```sh
make -C src/black-scholes-serial check
cmake -S src/black-scholes-serial -B /tmp/black-scholes-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/black-scholes-build
/tmp/black-scholes-build/black-scholes-accuracy --fixtures
```

The bounded suite checks all 37 source settings against the original CPU
functions and published rounded values; 1,296 controlled call/put pairs against
an independent long-double erfc equation, put-call parity and discounted payoff
bounds; 240,001 CDF/density/symmetry points; exact error-function branch
boundaries and their adjacent floats, underflow and infinite-tail cases; known
call/put values; and 12 zero-volatility/maturity limits plus near-zero cases.
The existing absolute `1e-4` setting tolerance is used for price mathematics;
source comparisons require identical FP32 bits. CDF/erf checks use absolute
`2e-7` and symmetry uses `1.2e-7`; these are validator-only FP32 error bounds,
not changes to any production acceptance threshold. Initial host fixtures
measured maximum CDF error `5.92877339174e-8`, controlled price error
`3.08875562807e-5`, and source rounded-table discrepancy `5.36441802979e-5`.

For full final-state evidence, create a **new, empty** capture directory and set
`BLACK_SCHOLES_CAPTURE_DIR` when running the original workload. It writes all
inputs (1,800,000,000 bytes), final kernel prices (200,000,000 bytes), and CPU
prices (200,000,000 bytes). Total: 2,200,000,000 bytes, without subsampling.
Capture files use exclusive creation, failing instead of overwriting evidence.
Earlier overwritten per-pass arrays are not retained; all 100 passes still
perform every original computation. Capture I/O is outside both timed regions.

```sh
# Run only when no original standard is already running or recorded.
mkdir /tmp/black-scholes-capture
cd src/black-scholes-serial
BLACK_SCHOLES_CAPTURE_DIR=/tmp/black-scholes-capture ./main 100
./accuracy /tmp/black-scholes-capture
```

The validator streams every actual input field, checks all 37 class counts,
both actual 50-million-element output arrays against freshly evaluated source
CPU results and scalar source operations bit-for-bit, and every kernel price
against fresh independent erfc mathematics and the source rounded-value table.
`-DBLACK_SCHOLES_SOURCE_REFERENCE` compiles the validator against read-only
original OpenMP kernel/CPU helpers instead; the executable must still be built
in this serial directory or its private logs. No nonserial target is run.
Captures are native host-ABI binary evidence (36-byte option struct, 4-byte
IEEE float), not a cross-platform interchange format.

## Source limitations

The source calculator divides by standard deviation without a zero guard.
At exactly zero standard deviation and exactly at-the-money forward, it
produces NaN (four controlled cases above), unlike the well-defined limiting
mathematical payoff. This source behavior is explicitly tested and retained;
non-ATM zero-volatility/maturity limits agree with the analytic payoff. The
source erf implementation saturates tails and FP32 subtraction can erase tiny
option values; error bounds measured on this suite are not universal pricing
guarantees. All native settings have strictly positive maturity and volatility.
The native program itself prints sums and an index, not a per-option PASS;
full-field validation is a separate genuine check. These checks establish
source fidelity and bounded mathematical accuracy, not financial suitability
or financial advice. Original Scott Grauer-Gray/QuantLib attribution comments
in the driver, structs, helpers and coefficients are retained.
