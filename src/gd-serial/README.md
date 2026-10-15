# GD serial

This is the scalar, canonical ascending-row/feature serialization of the
original OMP sparse logistic-regression gradient descent. `utils.cpp`, `utils.h`
and `reference.h` retain the original CUDA helper bytes and copyright notices.
`LICENSE` copies the repository license. No optimizer/library replacement,
threading, offload, RNG, early stopping, or cached training is used.

## Original workload and input

```
make
make run
# equivalent: ./main gisette_scale 0.0001 10 100
```

The original README specifies the LIBSVM
[Gisette training data](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/gisette_scale.bz2).
Decompress it as `gisette_scale` here (ignored, not packaged source). The authentic
text SHA256 is
`1373f866389039d804c2e8a6db5bb2b41c0de54c89eb45cfc74f82c731df38ec`.
The 84-byte `../gd-cuda/gisette_scale` in this worktree is only a tiny fixture;
the serial default deliberately uses the authentic owned input instead.

Rows are parsed in LIBSVM order, converted to FP32 then individually normalized
using the original double norm calculation. Each of the 100 physical updates
uses every observation and feature, starting from one zero vector; these are
not 100 independent runs. The objective is average logistic loss plus
`lambda*||x||^2/2`. Gradients accumulate in FP32 in ascending row/nonzero order,
and feature updates use the original FP32 expression and step size 10.
The displayed objective/error describe the state before the last update.

The original atomics/reduction do not prescribe a parallel FP ordering. This
port chooses the original serial reference ordering, not GPU scheduling or
bitwise GPU parity. The reference starts from the zero host vector, as CUDA
and OMP offload do; the OMP host fallback instead exposes updated x to the
reference and can fail by continuing training. Source native tolerances remain
`atol=1e-4`, `rtol=1e-3`; native PASS/FAIL remains stdout, not the process exit.
Nonpositive/nonfinite/out-of-int-range repeats are rejected rather than reading
source-uninitialized output. Valid repeats retain original atof truncation.

## Validation

```
make accuracy test
cmake -S . -B /tmp/gd-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/gd-build -j2
ctest --test-dir /tmp/gd-build --output-on-failure
# A fresh capture path is required; this reruns the full workload:
GD_CAPTURE=/tmp/gd-actual.bin ./main gisette_scale 0.0001 10 100
./accuracy --validate gisette_scale /tmp/gd-actual.bin
```

Capture writes the actual normalized CRS input once, and every iteration's
pre/post state, gradient, row dot/loss/prediction/gradient factor, objective sum,
L2 sum and classification count. Source CPU checks compare every captured
array bit-for-bit against the unchanged original reference functions. A
separately written raw parser and long-double normalization check every input;
independent stable logistic math checks every dot, loss, prediction, gradient,
coordinate update and regularized objective using explicit FP32 forward-error
bounds. This does not upgrade production precision or relax native tolerances.
Fixtures cover finite-difference gradients, a known strictly convex minimum,
bounded-step descent, conflicting labels, classification ties and sparse edges.

Capture I/O occurs outside measured intervals; row-observer stores still add
overhead within the instrumented kernel. Without capture, timing is one
continuous interval around the original training loop. The reference pass,
input parsing and validation are outside training timing. Neither timing mode
is a measured GPU comparison.

The original expf/logf formulas can overflow or lose small losses; all-zero
present rows divide by zero in the original normalization and are not silently
repaired. Alpha is not selected by line search; arbitrary inputs/steps need not
converge or monotonically descend. Controlled convex fixtures are not a claim
that the full dataset reaches its exact optimum in 100 steps, nor evidence of
test-set/generalization quality. Private full-state evidence and actual statuses
are recorded separately by the porting worker.
