# Damage: plain scalar host port

Build `make all check`; original standard `make run` is **50000000 1000**,
also specified by both original Makefiles and benchmarks.yaml. Two variants
each execute all 1000 physical calls. No warmup, caching, repeat cap or
convergence shortcut. Separate production translation unit prevents whole-loop
elimination; no LTO is enabled. Timings cover the complete repeated production
loop, with CPU reference checks and optional capture outside timing. The
original float nanoseconds-to-seconds factor and output timing label remain.

Authorities read in full: `../damage-omp/main.cpp`, `kernel.h`, all Makefiles,
CMakeLists.txt and LICENSE; `../damage-cuda/main.cu`, `kernel.h`, `reference.h`,
Makefile, CMakeLists.txt and LICENSE. Source data are generated, not external:
seed 123; unsigned wrap followed by modulus 2^63, multiplier
2806196910506780709, increment 1, double conversion, comparison **> 0.5**.
Exactly n bond draws followed by ceil(n/256) family draws. The former serial
shifted the wrong state and collapsed both variants into one loop; fixed.

The first variant explicitly serializes all 256 logical lane loads, then the
128/64/32/16/8/4/2/1 tree stages, each completed before the next stage. Only
lane zero publishes. The second selects the **authored OMP bounded integer
block-count reduction**, not a second call to the tree routine. OMP reduction
order is unspecified, but every sum is an exact nonnegative integer <=256;
ascending scalar traversal is equivalent for all defined inputs. CUDA uses
CUB BlockReduce for this variant; no vendor internals, storage or performance
are invented. Both publish the original double `1.0 - count/family` expression.

P1 defined-domain memory-safety choice: both original main family initializers
read a whole final block without checking n. Standard n has a 128-entry tail,
so the original host setup is undefined. Use the original reference/kernel's
valid-index domain when counting that family. No extra padding or RNG draws.
This does not claim equality with undefined out-of-bounds results. Input n and
repeat must be positive valid integers and sizes fit source signed indexing;
invalid CLI and capture I/O fail nonzero, instead of undefined behavior.

`source_cpu.cpp` is a literal local extraction of the CUDA reference loop;
not a production implementation and no nonserial build dependency. Native
validation checks every final count and original absolute 1e-6 double error,
plus finiteness and supplemental exact double-bit equality. Failure returns
nonzero. Native source checks are final-state checks after each variant, not
an assertion that all 2000 intermediate output snapshots were captured.
Every production call traverses and publishes every block again.

`check` exercises exhaustive ten-bond patterns, all-broken/all-intact/non--1
values, partial/full blocks and boundaries, poisoned publication, three
physical calls per variant, and RNG seeds. `check --scale N` is a separately
labeled untimed diagnostic (one call per variant), **not** the original native
standard. `check --capture DIR N` reads every actual saved value without
calling production. Independent math uses an unwrapped unsigned 128-bit LCG,
exact integer rational family floors, complement broken-bond tallies, and
long-double `(family-count)/family`. Production stays source integer/double.
The source's double-to-integer family rounding can theoretically differ from
exact rational floor near integer boundaries; the exact-floor diagnostic
fails rather than accepting such discrepancies silently. Source-vs-rational
damage cancellation is measured separately with the unmodified 1e-6 bound.
Generated families are >= surviving count+1, so damage is positive and <=1;
zero family is outside source-generated input and would divide by zero.
Count overflow cannot occur with 256 logical lanes; CLI bounds exclude source
index addition overflow. All-broken family is 1 and damage is exactly 1.

Set `DAMAGE_CAPTURE` to an existing directory to save native-endian i32 nlist,
family and both final i32 counts/f64 damages. Standard capture: 205,468,764
bytes (no sampling); input plus every final output only. Retain original
standard logs, real exit, source/binary hashes and all capture SHA256s in
`.porting-state/porting_logs/damage-serial`. No GPU is available: source audit
is read-only; no GPU numerical or performance parity claim.

Focused review: `python3 source_audit.py && ./check`. Validate the recorded
standard capture with `./check --capture <private-log-dir>/capture 50000000`;
do not rerun the long original standard when reviewing existing receipts.
