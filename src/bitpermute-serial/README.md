# Serial bitpermute

`make run` executes all original domains2^10,2^11,2^15,2^27,2^28 with100
timed repetitions after each initial permutation/warmup. Plain C++17 host
Make/CMake; no threads, offload or authored SIMD. All index visits and swaps
are recomputed; repeated involutions are not cached or skipped.

Production reverses a single 32-bit scalar index by five adjacent bit-group
exchanges; an independent base-two digit arithmetic oracle checks every initial
output. After timing, every final value is checked against independently derived
involution parity. Original value/index types and all standard shapes remain.

`make check` covers signed inputs, exact in-place/out-of-place results and repeat
parity using independent digit arithmetic, plus one million32-bit index probes.
Private source checks include the actual read-only CUDA CPU reference header.
Native success labels and timing shape are retained; malformed/nonpositive
repeat values now fail. No dynamic GPU execution is claimed.
