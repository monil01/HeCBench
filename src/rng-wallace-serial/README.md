# Serial Wallace Gaussian generator

Plain C++ translation of the original OMP/CUDA Wallace kernel. Every logical
block/lane and shared-memory barrier phase is retained, including both four-value
transform variants. The native workload is unchanged:

```
make
make run             # ./main 1000; 30 kernel +30 CPU-reference warmups first
make accuracy
./accuracy --full-shape
cmake -S . -B /path/to/owned/build -DCMAKE_BUILD_TYPE=Release
cmake --build /path/to/owned/build
ctest --test-dir /path/to/owned/build --output-on-failure
```

Native FP32 pool/output validation uses the original absolute1e-3 bound, with
explicit finite guards and nonzero failure exit. Strict positive repeat parsing
and checked allocations/I/O avoid undefined/false-pass behavior. No external
data, parallel runtime, GPU toolchain or GSL is needed by the active driver.

Optional `WALLACE_STATE_DUMP=/path/to/owned/prefix ./main 1000` writes complete
initial/warmup/final pool, output, correction and actual host RNG/cache states
outside the original timed region. `./accuracy /path/to/owned/prefix` verifies
every initialized value with independent long-double KISS/Box-Muller/radial math,
replays every call with the original CPU source, compares raw pool/output bytes,
and checks independent dense-matrix/energy identities and descriptive statistics.
Long double is test-only; production precision and arithmetic order are unchanged.

`reference.h` is copied from the original CUDA CPU helper. Existing author
attribution is retained in `constants.h` and `rand_helpers.h`. Seed1 deliberately
resets each call; the source uses a fixed orthogonal map and approximate radial
correction rather than fresh randomness each call. Statistical independence,
cryptographic quality, exact chi-square sampling and measured GPU equality are
not claimed. No result cache or alternative RNG is used.
