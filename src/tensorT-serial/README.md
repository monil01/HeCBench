# tensorT serial

The original `make run` workload is `./main 100`: 100 physical copies of a
200,514,600-element FP64 tensor, with fixed dimensions 41×13×11×9×76×50.
Input element `i` is exactly `double(i)`; there is no RNG or warmup. Axis 1 is
fastest; the output axis order is 2,3,4,6,1,5. No transform or mapping is cached.

The OMP/CUDA tile body is serialized as 34,200 logical teams of 256 lanes.
Each lane retains its FP32 reciprocal block decomposition. Every block first
loads all 5,863 active elements of its 5,900-double scratch tile, publishes that
complete load, then completes all lane-strided stores before scratch reuse.
Source reciprocal multiplication/truncation and integer strides are retained;
they are not replaced by integer division in the production kernel. Validation
checks every reachable reciprocal quotient against integer division; this is
a statement about these fixed dimensions, not arbitrary reciprocal division.

Build and test from this directory:

```sh
make all accuracy
./accuracy --fixtures
make run                         # original full 100-copy workload, not a quick test
cmake -S . -B /tmp/tensorT-build
cmake --build /tmp/tensorT-build
/tmp/tensorT-build/tensorT-accuracy --fixtures
```

`TENSORT_CAPTURE=/absolute/new/path make run` exclusively creates an optional
capture (3,208,236,056 bytes for the original workload): the entire actual input,
entire actual first output, and 100 complete-output bit-comparison ledgers.
Every later actual output is bit-compared in full before lossless repeat
encoding; this observer never supplies production data. Capture writing,
comparison and allocation are outside kernel timing. The reported source-style
FP32-converted average sums physical-call clock intervals; CPU clocks, serial
barriers and observer memory effects are not GPU timings or measured GPU parity.

```sh
./accuracy --validate /absolute/path/to/actual-capture
g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer \
  accuracy.cpp -o /tmp/tensorT-sanitize
/tmp/tensorT-sanitize --fixtures
```

The native 76-sample exact checker is retained, but is not sufficient evidence
by itself. Full validation compares all actual cells with a separate literal
source-CPU tile replay and an independent integer six-dimensional
decode/re-encode, exact known index values and explicit full bijection. All
100 actual output fields are covered through the checked lossless encoding.
Fixtures test every reachable reciprocal quotient, actual tile operations on
asymmetric signed fractional data, untouched output/padding/guards, unit axes,
corners and an exhaustive Cartesian box. Sanitizers use the actual first block,
not a shortened standard run. No tolerance or precision is relaxed; no GPU was
executed. Input/output are native-endian binary64; capture portability is limited
to matching integer/double representations. Positive integer repetitions are
required before allocation; invalid CLI inputs are rejected.

Modified 2026-10-15 from `tensorT-omp/main.cpp` and `tensorT-cuda/main.cu` for
serial lane/barrier preservation and validation. Original LGPLv3 terms are
retained in `LICENSE`; its incorporated GPLv3 text is in `COPYING.GPL3`.
