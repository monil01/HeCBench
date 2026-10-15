# Serial tiled KNN

`make run` retains 4096 references, 4096 queries, 68 features, k=20, seed2,
both original CPU computations and 100 complete tiled distance/selection/sqrt
pipelines. All 66016 original OMP teams (including harmless extras), 256 lanes,
16x16 shared tiles, five feature slabs and twelve trailing zero operations
are retained. Selection is the original strict insertion routine, not a library
sort; square roots are applied only to selected rows. Kernels use a separate
translation unit so repetitions are actual calls.

The standard passes the unchanged 0.001 distance tolerance with exact source
indices. Every actual input, final matrix entry and selected result has been
compared to source CPU arithmetic and independent metric/top-k mathematics.
The captured matrix is after selection: first20 rows hold selected square-root
distances, other rows retain raw SSD; it is not a preselection-stage dump.

Source precision limitation: independent exact-real distances swap six interior
rank positions (three adjacent swaps) compared with FP32 source arithmetic.
No top20 membership changes occur. Maximum swapped distance gap is
2.55641653244e-7. Source CPU, source kernels and independently sorted FP32 keys
agree exactly. The port preserves that rounding/tie behavior; it does not claim
exact-real rank ordering or silently switch precision/tolerance.

Validation only:

```
g++ -std=c++17 -O3 accuracy.cpp kernels.cpp source_cpu.cpp -o accuracy
./accuracy
KNN_CAPTURE=actual.bin ./main 100
./accuracy actual.bin
```

Do not rerun the original standard merely to inspect an existing capture.
Full-shape CMake and ASan/UBSan checks use one supplemental call, not100.
No GPU execution equivalence is claimed. Original author attribution remains
in main.cpp and the scalar kernel source.
