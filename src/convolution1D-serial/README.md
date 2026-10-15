# Convolution1D scalar source reference

This restores the complete `convolution1D-omp/main.cpp` work contract, checked
against the CUDA driver/kernels and original recipes (repository BSD-3-Clause).
All helpers are standalone owned files; no sibling header, OpenMP runtime or GPU
toolchain is required.

```
make
make run                         # ./main 134217728 1000
cmake -S . -B /owned/build -DCMAKE_BUILD_TYPE=Release
cmake --build /owned/build
/owned/build/convolution1D-serial 134217728 1000
```

Arguments are requested input width and physical repeat count. Width rounds UP
to a multiple of1024 **before** initializing every rounded input element with
`rand()%256`. It does not initialize a shorter vector then append zeros. Every
mask/type invocation restarts `srand(123)`; all10mask entries are one. The sweep
is mask widths3/5/7/9, then FP64/FP32/INT16, then basic/full-halo-tile/center-tile
with source outside-tile loads, then block sizes64/128/256/512/1024. Each of the
180 variants physically executes1000times:180000kernel calls and
24159191040000logical output writes per original run. There is NO warmup.

`kernels.cpp` preserves three DISTINCT authored source bodies. Basic is the
literal pragma-stripped OMP loop. Full-halo tiled loads left, center and right
cells for every source lane, completes the source publication barrier, then
performs all lane multiply/add loops. The caching-named source kernel retains
ONLY its authored center tile, source barrier and conditional outside-tile
loads; no new cache/result reuse is added. Each logical team and lane executes.
Existing source templates are retained, explicitly instantiated for the
original three types and five block sizes; no new template framework is used.
Kernel bodies reside in a separate translation unit (default build has no LTO)
and maintain actual-call counters, so repeated calls are not replaced by one
calculation. Compiler auto-optimization is allowed, but there are no authored
SIMD intrinsics, threads or offload constructs.

The operator is the source gather
`out[i] += in[i-floor(mask_width/2)+j]*mask[j]` for valid indices, with mask
order unchanged, not reversed to a generic library convention. Tiled halos
are explicitly zero-padded only beyond the complete rounded input. Main's
rounding guarantees all tiles are full; calling tiled helpers directly on a
nonmultiple input is outside the original defined domain. Positive CLI values
are checked and widths above `INT_MAX-1023` rejected before overflowing the
source signed round-up/halo expressions. Repeat accepts the full positive int
domain; boundary unit tests do not actually execute huge counts/allocations.

All original standard arithmetic is exact in its own type: input is0..255,
mask is1, and the largest sum is9*255=2295, below INT16 and FP32 integer limits.
Compound assignment and FP32/FP64 multiply/add order are unchanged. No double
production workaround is used for FP32/INT16. Native source CPU checks remain
absolute1e-3 and print PASS/FAIL without changing original native exit behavior.
Whole-output receipt and independent mathematical gates supplement that
print-only native status. Custom INT16 input/masks overflowing its source
conversion range, nonfinite arithmetic and arbitrary even/oversize masks are
not covered by the original CLI/domain or claimed cross-family equivalence.

GPU execution was unavailable. CUDA was audited read-only, not run; there is no
GPU bitwise/schedule/performance claim. Scalar times are real steady-clock
kernel-loop measurements, including source tile work and tiny call counter,
excluding source reference checks, evidence encoding/I/O and RNG setup.

## Accuracy and lossless evidence

`source_cpu.h` is the literal original reference helper, separate from all
production kernels. Native executes it against EVERY actual variant output
before that buffer is overwritten. `check.cpp` links NO production kernels;
it independently checks all observed input using a glibc additive recurrence
and source rand replay, all four full output arrays using exact integer prefix
differences, and boundary-weighted mass conservation. It also reconstructs the
observed typed arrays and executes the literal source CPU helper for all three
types and four masks. This domain's finite exact integers mean a native
abs1e-3 pass implies the exact unique typed result. The host-libc-specific RNG
check is NOT a cross-libc rand portability claim. `fixtures.cpp` independently
scatters each input contribution into output indices `k+radius-j`, testing
all types/families/blocks, constant boundaries, asymmetric/signed/fractional
masks/input, impulses on both global/tile sides and complete lane publication.

`CONV1D_CAPTURE=/owned/evidence` records ALL actual inputs, all10mask slots,
and EVERY actual variant's final output outside timing. The original integer
domain permits a bit-reversible observed-value codec: input uint8, output
uint16 little-endian. Every observed typed value is checked for exact raw-byte
round-trip equality, including the sign of zero; unrepresentable values fail,
never truncate. An existing canonical field is reused ONLY after comparing
the ENTIRE encoded actual field, after all raw typed round-trip comparisons.
Thus dtype/family/block/mask/build aliases are lossless, never sampled or
regenerated, and captured/expected data never feeds production computation.

One input plus four outputs at the original width use1207959552bytes plus tiny
mask/metadata. The authorized private `/tmp` directory is recorded explicitly
in `.porting-state/porting_logs/convolution1D-serial/evidence.path`; home logs
and builds stay below100MB. Preflight at full width/repeat1 is explicitly NOT
the original1000run. A separate once-guarded frozen lifecycle runs the real
original1000 with durable commands/PIDs/real exit files. Do not duplicate or
shorten it. Coordinator reviews/commits and may assume monitoring.

Focused read-only checks (use actual evidence path, NOT regenerated inputs):

```
python3 source_audit.py
g++ -std=c++17 -O3 -ffp-contract=off check.cpp -o /owned/check
/owned/check /tmp/hecbench-convolution1D-evidence.ACTUAL 134217728
python3 check_receipt.py /owned/native.log 1000 134217728
```

Private manifest/checkpoints record actual gate disposition, source/capture
SHA256, errors, exact full command receipts and any remaining long-job handoff.
