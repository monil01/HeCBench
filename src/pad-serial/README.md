Serial PAD reference derived from `../pad-cuda` (main, kernel, host task,
and all four support headers). No external input files are required.

Build with `make`; run the unchanged standard with `make run` (`-a 0.1`,
1000 rows, 999 columns, one added column, five warmups, 1000 repetitions).
`make smoke` is a separate small run; `make check` independently checks the
transformation against a forward, out-of-place oracle, including the full
standard shape, task boundaries, and corruption rejection. Checks require
bit equality, stricter than the source relative L1 threshold of 1e-6.

The default scalar type is double, exactly as in CUDA support/common.h.
`EXTRA_CFLAGS=-DDOUBLE_PRECISION=0` selects float; `REGISTERS` defaults to 32.
Initialization uses `srand(123)` and `(T)rand()/RAND_MAX`, followed by zeros.
Each repetition restores the packed matrix, loads a descending tile into
temporary registers, then stores values and zero pad columns in place.
Descending tasks replace synchronization flags and worker scheduling.
Logical `-i` controls tile size. `-g`, `-t`, and `-a` retain the source CLI
and worker validity checks but all tasks execute on one CPU thread.
`DP=yes` accepts out-of-range finite alpha for the source dynamic mode;
the same descending task sequence implements its dependency order.

Timing uses steady_clock and includes every reset, warmup and repetition,
as the original driver does despite its help describing warmups as untimed.
Allocation, initialization, and verification are outside the timed region.
The final output retains `Total padding execution time ... (ms)` and
`Test Passed`/`Test failed`. Failure returns nonzero. The source row-wise
reverse CPU oracle runs independently of the tile transform. Nonfinite
results fail; an all-zero reference requires exactly zero error.

Safety differences: malformed arguments, empty dimensions, negative padding,
zero total iterations and size overflow are rejected instead of invoking
undefined behavior. Padded alignment positions outside the actual matrix
are skipped; CUDA/host helpers can read beyond the matrix for some alignments.
The source help says 50 repetitions but its actual default is 1000; help here
reports the actual value. No device allocation/copy or parallel runtime exists.
