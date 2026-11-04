# Affine serial reference

`make run` retains the original command, authentic input and ALL physical calls:
`./main data/CT-MONO2-16-brain.raw result.raw 1000000`.
Both OMP and CUDA fixed geometry is512x512 native-endian16-bit unsigned RAW.
The repository input is present and matches the original CUDA/OMP data hash;
no substitute data or RNG is used. Existing tracked result.raw was archived
and bounded native output is byte-identical to it.

The original OMP pixel body is unchanged, in separate kernel.cpp with no LTO:
allpixels recomputed every physical call; no cached coordinate map, image,
repetition cut or generic transform library. Compiler ordinary constant folding
is not an authored precomputation. Separate-TU runtime repeat callsites are
audited. Source BSD-style copyright/conditions retained in code and LICENSE.

Actual transform is NOT a conventional rigid30degree rotation: forwardmatrix
is[.5cos30,0;.5sin30,.5] centered at256. Original FP32 constants/trig/determinant/
inverse/coordinate ordering, floorf and fraction calculations are retained.
Four-neighbor bilinear nesting then truncating unsigned-short conversion is
unchanged. Lastrow OR lastcolumn uses the floor sample (not a clamped bilinear
substitute). Outside fill WHITE(short1) is1, not65535. Original CPU helper
copied locally unchanged in separate reference.cpp, not production twice.

P1 safety: positive CLI iterations, complete RAW reads/writes/close checks,
and nonzero sourceCPU max-error now fail nonzero. Original max-error output
label/timing boundaries remain. Input extra bytes remain ignored as original;
short input is rejected instead of reading uninitialized stack. No source
precision, interpolation or native comparison tolerance is widened. CMake is
standalone host C++17, no OpenMP/GPU toolchain. GPU unavailable: read-only
OMP/CUDA source audit, NOT an executed GPU-match claim.

`make accuracy`; `./accuracy --fixtures` covers complete zero/constant65535/
constant73/horizontal/vertical/affine-ramp/edge-and-center-impulse images,
all262144 pixels, center/repetition invariants and every border class.
Independent math analytically solves the triangular inverse using4/sqrt3
(not source trig/matrix inversion), then explicitly models binary32 rounded
operations through long-double elementary-operation evaluation, barycentric
interpolation ordering and uint16 quantization. This exact quantized-source
model matches every authentic output pixel; it is separate test-only code,
never linked into production. All analytic source-neighbor/border indices
also agree. Interior56466, edge110, outside205568 pixels.

IMPORTANT continuous-ideal LIMIT: unrounded long-double triangular coordinates
and four barycentric weights can differ from the specified FP32-quantized
image. Authenticdata has59 pixels outside the unchanged runbook relative1e-3
criterion, maxintegerdifference2, coordinateerror7.8853e-5, maxdifference from
pretruncation idealgray2.32935. `accuracy --ideal-image input` (or
`--ideal-state state input`) explicitly exits2 for this, NOT continuous-ideal
PASS. Do not hide it by widening tolerance or upgrading production precision.
Root must review acceptance policy for this preserved source quality limit.
The nativeCPU/exactrounded-math gates are separate and pass at zero pixelerror.

Optional untimed `AFFINE_STATE_DUMP=/owned/path/prefix` writes ALLactual input,
native output and CPU output arrays (1572912bytes), plus shape/repeat header.
`accuracy --state prefix.state input` checks every field, source CPU replay,
exact quantized model, geometry and invariants; continuousideal discrepancies
are reported, not falsely labeled idealPASS. Full Make/CMake records+outputs
and bounded artifacts require only fewMiB, well below2GB. No subsampling or
other workers' artifact deletion. Original1million standard must complete;
bounded1/2/3 are not credited as that full standard.

Private logs contain original/data hashes, every gate/failure/limitation,
CLI/SAN/CMake evidence, source/body and repeated-call audit, freeze hashes,
managed foreground full jobs, real exits and coordinator checkpoint. No
staging/commits; root reviews/commits. Generated binaries/objects not committed.
