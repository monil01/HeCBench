# coordinates serial: source API projection

Original standard: **`./main 10000000 1000`**, FP64 then FP32. CUDA Make is
the argv authority; YAML has no test metadata and no OMP variant exists.
`utils.hpp` was already byte-identical to CUDA and is deliberately unchanged,
including the NVIDIA2022 Apache2.0 notice, original templates, alignment,
arithmetic and strict `<1e-3` equality helper. No precision/tolerance edit.

The source Thrust API is projected onto scalar per-element calls, with an opaque
`element.cpp` calling the exact source functor. `transform.cpp`, `reference.cpp`
and the original driver template are separate translation units, no LTO or
authored SIMD/concurrency/new template framework. Every production coordinate
is visited on EVERY call, no input/trig/result cache or collapsed repetitions.
The host reference makes TEN physical `std::transform` calls for each type,
as source; its shared functor is source design, NOT independent math evidence.
Opaque bulk calls preserve those ten repetitions too.

`srand(123)` occurs ONCE. Each type draws longitude`rand()%360-180`, latitude
`rand()%180-90`; FP32 starts AFTER all FP64 draws, not at a reseeded stream.
Original host-input→logical-device-input and logical-device-output→host-output
copies are retained; complete byte equality checks are outside timed regions.
All five logical source buffers exist per type. Origin is90,45. Source labels
`device transform`/`host transform` and original timer unit math are retained
for output compatibility, NOT GPU execution/performance equivalence.

The projection is the original equirectangular **origin-minus-location** model,
using circumference40000km, not 2*pi*EARTH_RADIUS_KM or another Cartesian model.
Float coordinate subtraction/midpoint stages remain float; degree/scale
constants, multiplication and cosine use DOUBLE even for FP32. Result rounds
back to T at the original function boundaries. No added precision upgrade.

## Verification

Standalone host builds: `make`, or
`cmake -S . -B build -DCMAKE_BUILD_TYPE=Release` then `cmake --build build`.
`make check` runs prerequisites including ONE fullshape diagnostic, NOT1000.
It refuses to overwrite an existing full capture. Source, staged rounding,
independent long-double real projection, independent glibc RNG recurrence,
complete actual arrays, exhaustive integer-grid endpoints/tails, native strict
comparison boundary, vector algebra, ASan/UBSan/leaks and CLI/alloc/I/O guards
are checked. The unchanged source header's templates are retained; no new
authored templates beyond the existing driver template were introduced.

The independent ideal is x=(90-lon)*(1000/9)*cos((lat+45)*pi/360),
y=(45-lat)*(1000/9), in long double with independently computed pi. Strict
absolute1e-3 is preserved, not widened or made relative. Before any1000call
standard, every actual FP64/FP32 field was checked. Max errors for generated
integer inputs: FP64x5.48006085e-12km,y1.21236354e-12km;
FP32x0.000976552849359km,y0.000434027777778km, zero violations. The integer
domain including endpoints[-180,180]×[-90,90] is exhaustively checked too.
This supports the actual generated integer domain, not unrestricted arbitrary
fractional/nonfinite inputs or GPU internal trig/order/performance claims.

Independent prescribed-stage checks round coordinate arithmetic to T, retain
double constants/products/angle, and use long-double cosine rounded to double.
A small explicitly declared binary64-ULP libm diagnostic envelope is NOT a
replacement native/physical tolerance; observed staged deviations were ZERO
for the complete actual domain. Every actual output/ref word also matches the
original CUDA helper compiled as a CPU source control. No GPU available/claimed.

## Complete actual fields / full lifecycle

`COORDINATES_CAPTURE=/prefix` writes `/prefix.f64.bin` and `.f32.bin`:
4native-endianuint64 header words: magic0x434f4f5244303031,type0/1,N,stride16/8,
then complete input, output, reference arrays, each N×stride bytes (x,y pairs).
Full raw totals480000032+240000032=720000064bytes, no sampling. Repeat is
recorded in command/process receipts, not array header. Device-buffer copy
equality is checked on every actual byte before deduplicating their host copies.

`COORDINATES_COMPARE=/prefix` compares every actual byte with those complete
files and EOF, no second full capture. Dedup is by complete actual bit equality,
not reconstructed inputs, expected math, sampled hashes or ideal equivalence.
Choose capture OR compare. I/O is outside source timed regions. Failure exits
nonzero; numerical native FAIL also propagates nonzero instead of source return0.

`standard.py` is a duplicate-guarded managed FOREGROUND lifecycle. It freezes
owned production/both builds/oracles/full rawfields/original sources, then runs
Make original1000 and full source/physical math, then CMake original1000 and
same full actual validation. Each native visits10bcoordinates per type,20btotal,
plus10physicalhostreferences/type (200mcoordinates). Real logs/exits/PIDs/times
and final frozenhash receipt are under the matching private recovery directory.
Root may accept a frozen long-run handoff, and owns review/commit. Do not restart
or rebuild a frozen live run. No global tracking or other ports are modified.
