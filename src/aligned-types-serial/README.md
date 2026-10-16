# Aligned types: scalar host reference

Source: `../aligned-types-omp/main.cpp`, cross-audited against CUDA's full
`testKernel`, type declarations and `testCPU`. The NVIDIA copyright/EULA notice
is retained in the driver and verbatim source type header. No data download,
random generator or warmup is present. `benchmarks.yaml` has no test metadata.

`make run` executes the original no-argument workload: `(50000000 & 0xffffff00)`
= **49,999,872 bytes**, each of **13 type families**, **1,000 physical copy calls
per family**. Timing includes only the original repeated typed assignments.
All original type alignment attributes, widths, field ordering, assignment,
buffer clearing, throughput denominator and native validation predicates remain.
Logical OMP work items and CUDA guarded lanes are independent; the plain host
loop visits exactly every valid element with no collective/shared state.

The old serial numerical loop was already correct, but CMake incorrectly
depended on the parent MODEL omp helper. Standalone CMake now builds only host
C++. Copy overloads are external to the driver, compiled without LTO, automatic
loop/SLP vectorization or loop-to-memcpy conversion. Existing driver/validator
templates are retained; no new template framework, SIMD intrinsics, concurrency,
generic memory-copy production kernel, or repeat cache was introduced. GCC may
lower ONE aggregate assignment to 16-byte register load/store moves; that is
compiler aggregate lowering, not authored SIMD or multi-element vectorization.

## Byte and padding contract

All families have no internal field gaps. `uint3_misaligned` has size 12,
alignment 4; `uint3_aligned` has size/alignment 16, with only its first 12 bytes
being user fields. Its final four padding bytes are **unspecified by C++ and
explicitly excluded by the original validator**. We preserve typed assignment,
not a fabricated rule to copy/zero padding. On the pinned GCC host, the literal
original source control and repaired program also agree on every raw padding
byte; this does not claim portable GPU padding parity. Original malloc-backed
typed-buffer idiom and native unsigned byte pattern are preserved. The supported
source widths are checked (8-bit byte, 16-bit ushort, 32-bit uint), and source
maximum alignment 16 is supported by host malloc.

Input byte at coordinate `i` is `(i+1) mod 256`, including wrap 256 -> zero;
there is no srand/rand. Each type copies floor(memory/sizeof(type)) full records.
Any incomplete tail stays zero after the original clear. Native size is a
multiple of all record sizes; fixtures additionally cover incomplete tails,
zero counts, aliasing, arbitrary bit patterns and block-edge counts.

## Reproducible gates

```
make
make check
cmake -S . -B build && cmake --build build
# Bounded native verification, all 13 families x 1000 copies:
./main 4096
```

`make check` is prerequisite-only: independent positional field/packing math,
all thirteen ABI layouts and member offsets, source control derived mechanically
from original OMP (only pragmas/runtime header removed and observation added),
native validator corruption/padding checks, alias/tail/canary fixtures, ASAN+
UBSAN, standalone CMake and allocation/capture/CLI guards. Smaller fixture
drivers are explicitly labeled and never presented as the original standard.
The source control is not reused production and the independent oracle does not
use either typed-copy implementation.

The historical one-shot foreground standard runner records actual exits and runtime before
running the full original source CPU control, comparing **all 649,998,336 raw
output bytes**. It then independently checks every payload byte from its
positional input formula and every incomplete tail, checks all native PASS
lines and frozen source/binary/control hashes. It never launches a second full
native if `standard.started` already exists. Do not remove that guard or alter
frozen sources during a live run.

Optional `ALIGNED_TYPES_CAPTURE=/existing/empty/directory` saves whole input and
13 whole outputs, outside timing, with exclusive creation and checked IO:
**699,998,208 bytes total** (under 0.7 GB, no sampling or lossy aggregation).
The raw padded bytes are retained and hashed too. A reduced verification run
is available with `./main 4096`: the optional byte count is rounded down to
a multiple of 256, just as the standard size is. All 13 type families and all
1000 physical copies per family remain enabled. The default no-argument
invocation is unchanged. Byte counts below 256, malformed counts and extra
arguments fail explicitly. Allocation and capture failures are nonzero, never
fake PASS.

Evidence is private under `.porting-state/porting_logs/aligned-types-serial/`.
The historical full-size freeze belongs to the earlier committed source, not
to subsequent intentional CLI edits. Do not overwrite that frozen evidence or
run its over-budget workload under the current 30-second policy. For current
reduced evidence, create a new capture directory and run:

```
ALIGNED_TYPES_CAPTURE=/path/to/new-directory ./main 4096
python3 check/validate.py /path/to/new-directory 4096
```

No accelerator toolchain/hardware is required: cross-model checking is a
literal original-source CPU comparison plus manual/mechanical OMP/CUDA source
audit, not a claim of a GPU execution. Source accuracy is exact (no tolerances).
