# zeropoint serial

Original standard: `make run` → `./main 10000000 100`. OMP and CUDA agree
on shape, seed123 and100physical kernel calls. No discarded/cached calls:
production is the entire literal OMP loop, compiled in an opaque TU without
LTO/vectorization. No new templates, authored SIMD, threads or offload. The
independent input draws are not sorted; this is not a min≤max precondition.

All source expressions remain intact, including FP32 input divisions and
float `fabs`/`fmax` overloads before assignment to double, widened endpoint
products, fminf/fmaxf extension through zero, FP64 range difference/division
rounded into FP32 scale, 0.1 fallback, endpoint-error strict `<` selection
(ties FROM MAX), symmetric midpoint override, clamp order and nearbyint RNE.
Quantization bounds are **qmin=-127,qmax=127**; symmetric internal endpoint
bounds are **-128,+127**, not a changed public qmin. The source does not
always emit zero: generated standard results include -127,0,+127.

`overloads.cpp` compiles with the original host header ordering and proves
unqualified `abs(double)` returns double (not truncating int), `abs(int)`
returns int, and `fabs(float)`/`fmax(float,float)` return float on this host.
Other toolchains' overload resolution is not claimed without that probe.
Default FE_TONEAREST is required explicitly; production does not set a different
rounding mode or precision. Source work and input/output types are unchanged.

`reference.cpp` is the original CUDA CPU helper, with std::min/std::max as
written, not production called twice. Production uses fminf/fmaxf, not a
generic interchangeable replacement for NaNs/signedzero. Default build uses
only owned files; original source and LICENSE attribution are preserved here.

Native check is exactly `zp != zp_ref || scale-scale_ref > 1e-3f`, **one-sided**
as source, not a new absolute tolerance. Numerical FAIL and allocation/capture
failures now propagate nonzero exit. Additional source/math gates compare
actual fields exactly, without weakening or replacing the native predicate.

## Additional verification and known source limitations

`make check` does NOT run100calls. It includes bounded source/IEEE/real-range
fixtures, mechanical independent OMP/CUDA/CPU-reference controls, independent
LCG/generate-canonical verification of every actual raw RNG draw, sanitizer,
CLI and allocation/I/O/rounding/corruption guards. A fullshape ONE-call diagnostic
captures all6arrays and checks all10million actual elements. Fullshape sanitizer
also visits all10million values. An independent long-double oracle models both
real ranges and prescribed FP32/FP64 rounding sites; it uses a separate explicit
ties-to-even algorithm. Long-double is test-only, not a production upgrade.

For actual generated [-1,1] inputs, all fields are finite and exact-source
agreement and exact-real zero-point agreement hold. The additional scale
forward-error envelope is derived from original IEEE rounding stages (4float
eps), not a new native tolerance. The measured maximum relative deviation from
the independent real-range model is recorded in private full-math receipts.

Source does NOT guarantee physical correctness for arbitrary float bit inputs:
very large finite ranges can overflow the adjusted FP32 endpoint to infinity;
positive subnormals can vanish when endpoint errors add to127, changing the
chosen zero point vs exact-real arithmetic. Straddling subnormal divisions can
also underflow the adjusted endpoints to zero, disabling the later symmetric
midpoint override. Controlled tests deliberately retain
these effects (`quality.cpp` reports exact cases). Inputs with NaNs that lead
to NaN→int are outside the original generated domain, not silently made valid.
Original signedzero/NaN min-vs-reference semantics are not claimed identical.
These are disclosed source limitations, not repaired with tolerance/precision
or model changes. No GPU execution/performance equivalence is claimed.

## Complete capture budget and full standards

`ZEROPOINT_CAPTURE=path` writes a native-endian32-byte header then six complete
arrays, **min,max,production-scale,production-zp,reference-scale,reference-zp**,
each N×4bytes. Header4uint64 words: magic0x5a50303030303031,N,6,4. No sampling.
Repeat is recorded in command/runtime receipts rather than array header.
`ZEROPOINT_COMPARE=path` compares every actual output/input byte with an existing
complete capture (including header and EOF), nonzero on any mismatch. It never
creates another large file. Set capture OR compare, not both. I/O is untimed.

Private raw storage retains one240000032-byte actual-fields.bin from fullshape
diagnostic. Original Make100 and CMake100 each compare all240000032actual bytes
to it before zero-exit acceptance. Deduplication is only by full actual bit
identity, never math equivalence, hashes of sampled fields or reconstructed
data. Each native standard is followed by full-field source/independent math.
Total owned forecast <245MB vs400MBbudget, preserving PRNA3.5GiB reserve.

`standard.py` runs Make then CMake sequentially, original100calls each, guarded
against duplicate starts; managed foreground only. Durable real process IDs,
commands/exits/logs, complete array hash and all frozen-source/binary hashes
are in the matching private recovery directory. Root owns review/commit.
