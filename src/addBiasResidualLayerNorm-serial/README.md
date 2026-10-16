# Serial residual layer normalization

Build with `make`. The standard `make run` remains `./main 10000`, using
4096 batch rows, hidden widths 256 through 8192 (powers of two), and both
FP32 and FP16. Each case retains 100 warmup/reference passes.

For bounded verification, use `./main 2 8`: the optional second argument sets
batch rows, reducing matrix storage and row-wise work by 512 times versus
the default. All hidden widths, dtypes, arithmetic and original native
tolerances remain unchanged. Repeat and row count must be positive integers;
the row count is bounded to avoid overflowing the source's integer indices.

The owned kernel is the original NVIDIA Apache-2.0 OpenMP body with pragmas
removed; its copyright/license notice remains in kernels.h. The CPU reference
is owned locally, extracted from the original CUDA reference with only its
OpenMP pragmas removed. No sibling include path or accelerator compiler is
needed. `cmake -S . -B build && cmake --build build` also builds the checker.

For same-input independent verification:

```
make main accuracy
# Use a new, empty owned directory for each run.
RESIDUAL_LN_CAPTURE_DIR=/path/to/new-directory ./main 2 8
./accuracy /path/to/new-directory
```

Capture exclusively creates twelve files, one per dtype/width. Each records
the actual input/bias/gamma/beta, actual 100-pass warmup output and native CPU
reference, and actual final timed output. Observation is outside kernel clocks;
the cumulative residual state is never reset between passes. Missing directories,
existing files, truncated/corrupt evidence and numerical failures return nonzero.

The checker replays the original CPU helper on those same inputs and separately
computes long-double row moments with source-dtype storage rounding after the
residual update and normalization. Its FP16 oracle rounds on the IEEE binary16
lattice independently of production casts. This checks the quantized source
model, not an unquantized estimator. All 100 warmup and 2 timed passes are
replayed; every warm/final element is checked. The original tolerances remain
FP32 absolute1e-4 and FP16 absolute0.5. Measured independent maximum errors were
2.146e-5 and0.0078125 respectively, with2774161checks and zero failures.
No production precision, arithmetic, RNG ordering or tolerance was changed.
Reduced verification does not establish full-size accuracy or completion.
