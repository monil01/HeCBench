Plain serial CPU port of `kmc-cuda`. The original LIBSVM 3.17 host solver,
header and driver are retained, including command-line defaults, libc's
initial `rand()` state, stratified fold shuffling, training, prediction and
probability/regression options. The license is in `COPYRIGHT`.

Build with `make`. The standard command remains `make run`, executing
`./main -v 10 gisette_scale` on all 6000 training examples and 5000 features.
The dense reader includes the original zero feature at index 0.
The standard input is the public LIBSVM training dataset, not the tiny
synthetic file presently in `gd-cuda`:
https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/gisette_scale.bz2

To retrieve it from this directory:

```sh
curl -fL https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/gisette_scale.bz2 -o gisette_scale.bz2
bzip2 -dk gisette_scale.bz2
make run
```

SHA256 (compressed): `26d95cd35c9c51d1b25f5741dc95c0482278aab85a90f1920aa6152616b23d41`
SHA256 (decompressed): `1373f866389039d804c2e8a6db5bb2b41c0de54c89eb45cfc74f82c731df38ec`
Downloaded data and binaries are ignored by git.

All matrix stages remain: float conversion, transpose, double norm
accumulation with the original `pow(float,float)`, float matrix-vector
products, double RBF exponential, precomputed sample IDs and kernel rows.
The matrix-vector sum uses increasing feature order. GPU library reduction
order is not reproducible bit for bit. No fast math or contracted products
are enabled. Missing trailing features in a shorter row are zero-filled
instead of reading the original driver's uninitialized allocation tail;
equal-dimensional standard inputs are unchanged.

Average timing covers each vector copy and matrix-vector multiplication;
total timing covers the matrix calculation and exponential/output row
materialization. Input, conversion, transpose, norms, SVM folds and optional
verification remain outside the respective timed regions. GPU allocation,
transfer and handle management have no host equivalent. Only the average
GPU-specific timing label changes to `Average kernel matrix execution time`.

Set `KMC_VERIFY=1` for an independent, untimed direct squared-distance
long-double kernel audit. Every pair is checked for inputs up to 64 rows;
256 deterministic pairs (including diagonal entries) are checked otherwise.
Tolerance is `1e-3 * max(1, abs(expected))`; SVM termination remains the
original `1e-3`. Normal stdout has no added PASS/FAIL line.

`smoke.svm` is a distinct analytic two-cluster fixture; ten-fold accuracy is
100%. `smoke-fractional.svm` checks input rounding and exponentials.
`accuracy.cpp` validates the two-point SVM against its closed-form dual
optimum, intercept, margins and predictions, without rerunning SMO:

```sh
g++ -std=c++17 -O2 -ffp-contract=off accuracy.cpp svm.cpp -o accuracy
KMC_VERIFY=1 ./accuracy
KMC_VERIFY=1 ./main -v 10 smoke.svm
```

No OpenMP sibling exists. Native CUDA comparison is unavailable on the
current host (no nvcc, CUDA installation or NVIDIA device). Original CUDA
sources were read-only throughout; host solver/driver/header copies match
their originals byte for byte. Full evidence is in
`.porting-state/porting_logs/kmc-serial/` at the repository root.
