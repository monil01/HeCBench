# Serial Haversine

`make && make run` executes the original full shape and all **100 physical
calls**: 2097152 cities x six reference cities = 12582912 distances/call,
1258291200 total point evaluations. One FP64 kernel family, no RNG.
Production is plain scalar C++ with no authored templates/SIMD/concurrency/offload.

The literal original spherical Haversine body remains unchanged: latitude and
longitude are degrees; radius is exactly 6371.0 km; sine/cosine/square-root/
arcsine are double. The unparenthesized source degree macro preserves the
written `angle * M_PI / 180.0` operation order. No higher precision, clamp,
ellipsoidal/geodesic library, cached distances, work reduction or altered
reference/index order is introduced.

## Input provenance and path correction

The pre-existing ignored `locations.txt` has2097152 rows and SHA256
`bf9ceaa11e9f0f47157c4a58d355117ba5c7535f00f3b7630525fd19810cb208`.
Current OMP Make reads that file directly; the legacy serial/CUDA Make path
`../geodesic-cuda/locations.txt` is a symlink to that same owned file. It does
**not** match original DVC data. Both the old file and nonserial symlink/Make
files are preserved unchanged, rather than overwritten or silently authenticated.

Original authority is `../geodesic-sycl/locations.tar.gz.dvc`, MD5
`03ce97e6d0c09f8be45907295e5d78c4`, size18030711. Exact archive recovered from
`https://hecbench-geekdude.s3.amazonaws.com/files/md5/03/ce97e6d0c09f8be45907295e5d78c4`
only into owned ignored `data/`. Extracted `data/locations.txt` SHA256 is
`bc4c478e35054ef4a3e2264f184698533af9c74aff301df389d0a4ea80e23caf`.
Serial Make now explicitly runs `./main data/locations.txt 100`.

The authentic file has2243854 rows. The original driver deliberately stops at
the first2097152 pairs; this source-defined prefix is preserved, not a new
input cap. Reference indices remain one-based
436483,1952407,627919,377884,442703,1863423, in exactly that order. The six
input blocks and actual reference coordinates are checked in full. No
synthetic standard data or reduced standard repeats are used. Data is external
and ignored, like other benchmark datasets.

## Host integration and failure behavior

Standalone CMake builds host-only `haversine-serial` and
`haversine-serial-check`; it no longer invokes a copied OpenMP parent macro.
`distance_kernel.cpp` contains the original point loop in a separate TU,
called physically for every repetition without LTO. Counters increment at
actual call/point execution; they do not substitute analytical answers.
Real chrono time surrounds only the counted calls, using the CUDA source's
`Average kernel execution time ... (s)` label. No input/reference/dump/checking
is inside that timed region.

Malformed/short/nonfinite/out-of-geographic-range input and nonpositive or
malformed repeats now fail instead of hanging, reading uninitialized data or
silently doing no work. Allocations are freed on error. The source maximum
error stdout line remains. Native verification additionally rejects nonfinite
and mismatched values and returns failure; the old max loop silently ignored
NaN. Since the source had no comparison epsilon or pass threshold, the
runbook default1e-3*max(1,abs(expected)) is used, without changing the formula.
Full artifact checks require finite source/result **bit equality** separately.

## Source comparison versus physical accuracy

`make check && ./check` uses the pristine original host FP64 body and a
mathematically separate long-double unit-vector cross/dot `atan2` central-angle
oracle. Test-only source_cpu.cpp also compiles the actual original OMP distance
source read-only, with pragmas ignored (no OpenMP flag/runtime/threads), using
local host types to avoid the original header's SYCL fallback. This function
is never linked into production. Tests cover both poles, dateline, coincident
and tiny angles, latitude/longitude ranges, 256-lane boundary tails, all logical
points and physical repetition counters. Antipodal sweeps report raw error and
any source nonfinite cases separately; no tolerance/precision workaround or
silent clamp is used to make such cases agree.

This is a radius6371km sphere, **not an ellipsoid**. Source roundoff near
antipodes loses angular resolution; bounded diagnostics find up to about0.19m
finite error despite much smaller ordinary-data error. Such diagnostics are
not blanket physical-accuracy claims, and spherical-versus-real-Earth model
error is not measured by a same-radius spherical oracle. GPU is unavailable:
original CUDA is source-audited only, not measured GPU agreement. Its vendor
fast-math build is not claimed bit-identical to deterministic host libm.

`HAVERSINE_DUMP=/owned/path ./main ...` captures the actual full input tuples,
final output, original host expected array, shape/repetition header and actual
execution counters outside timing. `./check dump.bin data/locations.txt`
checks every actual input/reference mapping and all12582912 outputs, both
against pristine source bits and independently against vector geometry. It
also requires original full shape/100 calls. `./check --source-data input`
is a full-prefix source/math diagnostic, not a reduced native standard.

Private logs contain authentication, source audit, source/physical errors,
Make/CMake/SAN/CLI gates, full-standard real exits, frozen hashes and manifest.
Root reviews/commits; generated data/binaries/dumps/logs are not staged.

## Two separately verified full input contracts

Both datasets above are preserved and were executed separately with ALL100
physical calls,2097152cities and all six original references. Canonical DVC
data remains the explicit `make run` default; it is not silently described as
coverage of the different current user-edited OMP Make dataset.

- Canonical DVC input: actual full artifact/source/independent spherical checks
  passed; maximum same-sphere error5.53210810494e-11km.
- Preserved user/legacy `locations.txt`: its distinct full100-call run and all
  actual fields/source/independent spherical checks also passed; maximum
  same-sphere error2.02405381344e-9km. Its old SHA and the nonserial Make/symlink
  remain unchanged, not relabeled as canonical DVC data.

An explicit legacy compatibility run from `src/haversine-serial` is:

```sh
./main "$PWD/locations.txt" 100
```

Each artifact was checked in full by optimized, CMake and ASAN/UBSAN/leak
validators,113246211assertions per dataset per validator. This does NOT claim
the100-call production binary itself ran under SAN or CMake. Frozen production
was unchanged for the second dataset; only this documentation was supplemented
after both runs and all source/hash/mathematical gates completed. Neither result
is a measured GPU match or an ellipsoidal-Earth accuracy claim.
