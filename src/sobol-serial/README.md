# Serial source-polynomial generator

`make run` preserves the original `./main 1000000 1000 100`:100 physical
generation passes over one million vectors in1,000 dimensions,100 billion
output writes. The inherited repeat-to-one cap is removed. Source128-lane
teams,shared direction publication,dimension grid and strided Gray-code
recurrence remain; the serial file/symbol names retain their original history,
but no offload runtime or GPU compiler is required. CMake is standalone C++17.

The full standard completed with original L1-Error0 and PASS. All one billion
actual final values matched the original sequential CPU gold and independent
random-access Gray-code mathematics, using independently reconstructed direction
words from truncated GF(2) formal power-series inversion. Every source-table
direction word across all10,200 dimensions also passed that arithmetic check.
Output retains the source Q0.32-to-FP32 conversion; rounding can produce1.0,
so this is not an exact real-valued or universally half-open float representation.

## Important original coefficient limitation

The original OMP and CUDA coefficient tables are byte-identical and contain22
even initial numerators where a nonsingular Sobol net requires odd values.
Two affected dimensions,447 and627, occur in the standard1,000-dimension run.
Dimension447 produces only1,024 distinct values in its first2,048 draws;
dimension627 produces2,048 distinct values in its first4,096 draws.
These are explicit source-quality failures,not hidden by the arithmetic PASS.

This reference preserves the supplied coefficients. It does not guess replacement
values or claim that every original dimension forms a valid quasi-random net.
Exact prescribed-polynomial arithmetic and source agreement are different from
certifying the quality of that original coefficient set.

## Supplementary checks and usage

`make check` runs130 cases/88,033,483 checks:all326,400 direction words,
known first-dimension sequence,dyadic-bin properties on selected nonsingular
dimensions,the two degeneracy witnesses,whole actual CPU/math fields,canaries,
grid thresholds95/96 dimensions,vector boundaries1..16,385 and repetitions1/3.
The same suite passed CMake/CTest and unsuppressed ASan/UBSan. Make,CMake and
sanitized drivers also passed three real bounded snapshots each,48 invalid
argument cases,three output-I/O failures and an allocation-failure guard.
These are not full-billion-value100-repeat CMake/sanitizer runtime claims.

The optional `SOBOL_STATE_FILE=<path>` saves observed direction,output and gold
arrays after timing; `./accuracy <path>` validates every saved field. It never
provides expected values to production. The original full capture is roughly8GB.
Array deallocation is corrected to delete[],unsigned direction initialization
makes the intended high bit explicit,and invalid sizes/repeats are rejected.
The source's native FAIL-return0 and FP32 aggregate L1 arithmetic are retained:
exit0 alone is not an accuracy gate. Require the native labels and actual-array
checks. No GPU execution,unique GPU-bit pattern or speedup is claimed.
