# Serial rainflow

`make run` retains original100,000 histories and100 complete rainflow passes,
seed123, source lengths100..1000 and FP64 rand()/RAND_MAX input. Host C++17
Make/CMake, no threading/offload/authored SIMD or cached repeated cycle results.
Production extrema/point-stack bodies are byte-identical to original OMP.

The scalar three-double result struct retains the preferred OMP32-byte
alignment/storage layout. No input/output binary struct ABI is imposed.
Every count/range/mean is independently verified BEFORE the original reference
overwrites the shared results; original count check/PASS/FAIL/zero-exit behavior
remains. Additional value-check diagnostics are outside timing on stderr.

The oracle separately derives turning points from derivative direction events
and uses value-list cycle removal/residual rules. Exact counts/ranges/means
are required, not only equal result lengths. Endpoint zero-range cycles and
equal-range closure retain source semantics. `make check` covers known triangles,
plateaus, many histories and half-total-variation conservation plus corruption.
Malformed/overflow/unsafe allocation inputs now reject safely. Source reference
helper is a read-only include from ../rainflow-cuda; no GPU execution is claimed.
