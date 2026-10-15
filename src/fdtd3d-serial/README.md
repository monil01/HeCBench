# Serial 3-D finite differences

`make run` preserves the original 192x184x184 inner volume, radius4 and
90 timesteps, including the complete original host reference and seeded random
halo. Five coefficients remain exactly source FP32 0.1f. The header's maximum
timesteps hint is not imposed: the original Make standard explicitly uses90.
Only radius4 is implemented by the source kernel; other advertised radii are
explicitly rejected instead of silently running a mismatched stencil.

The kernel retains every 32x8 logical lane, XY team, four in-front/four behind
rolling Z values, separate shared-center/halo publication phases, exact
six-neighbor-per-radius FP32 expression and global ping-pong barrier. It is not
replaced by the naive host reference. Only undefined out-of-allocation reads
from unused partial-tile lanes are defined as zero; valid stencil neighborhoods
and frozen boundary values are unchanged.

The standard completes 585031680 interior stencil updates. All7372800 actual
final floats, including halos, match a direct source-expression control exactly
and independently pass a wide-precision, differently grouped weighted-neighbor
model. The original host comparison passes its unchanged1e-4 tolerance.
No physical wave-energy/conservation or executed GPU equivalence is claimed.

Strict CLI/size/allocation checks, owned argument-string cleanup, and finite
absolute-denominator comparison fix unsafe source cases. Valid positive-input
standard math/output/timing are unchanged. Original native FAIL still returns0;
harnesses must require PASS, not only exit status. Timing covers only the tiled
timesteps. Optional `FDTD_DUMP=prefix` emits actual input/coefficients/host/tiled
final fields after timing for validation; production never reads this dump.

Validation only (logging stubs apply only to the test executable):

```
g++ -std=c++17 -O2 accuracy.cpp FDTD3dGPU.cpp FDTD3dReference.cpp -o accuracy
./accuracy
./accuracy prefix.bin
```

161 bounded fixtures cover partial tiles, fixed halos, zero/identity/impulse,
negative data,90 steps and negative/NaN comparator rejection. Make/CMake and
ASan+UBSan supplemental checks include actual 97x99x96 two-step fields and
the full original geometry for one sanitized step; full90SAN/CMake is not
claimed. Source NVIDIA license notices remain in all original helpers.
