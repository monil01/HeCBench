# Serial sparse triangular solve

`./main matrix.mtx repeat` restores the original driver contract. The reader
accepts coordinate real, integer or pattern Matrix Market files, expands
symmetric entries, crops to the leading min(rows,columns) square, retains
every strictly lower entry (including duplicates) and adds a unit diagonal.
All retained values become double precision one. The reference vector is all
ones; the right hand side is the matrix-vector product. A forward solve runs
once as warmup, then physically executes each requested timed repetition.
The original relative L1 bound is 1e-4; this port retains its stricter1e-10
validation. No GPU synchronization or parallel scheduling is claimed.

The original bundled input is `../sptrsv-sycl/lp1.mtx.tgz`; `make run` checks
its SHA256 and extracts its sole `lp1.mtx` member locally. Verification uses a private authenticated
extraction and never writes into the source sibling. Its original534388-row
matrix and2000 repeats are the standard workload.

`./main --synthetic repeat [size]` is an explicitly separate extension. It
retains the previous weighted bandwidth4 matrix, varying reference vector,
double precision solver and requested repetition count without an added
warmup. Those synthetic cases verify the solver API and are not described as
the original matrix-file workload. No RNG is used in either path.
