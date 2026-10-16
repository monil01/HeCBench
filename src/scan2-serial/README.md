# scan2 CPU serial reference

Build with `make` (g++ only); `make run` executes the original
`1000 33554432 256` standard. `make check` checks all stages against an
independent descending-index FP32 recurrence, including the full standard
length and a separate exact-real prefix error bound. CMake builds the same
source targets. Legacy Makefile.aomp/nvc entries now alias the host Makefile.

The implementation visits every logical block/lane and separates cache
computation from shared-buffer writes at each original barrier. It retains
the paired-lane FP32 tree, block sums, pScan and reverse block-addition
hierarchy. It is not a left-fold replacement. Contraction and compiler
vectorization are disabled; there are no authored SIMD/concurrency/offload
constructs.

Original OMP pScan uses unsafe `block[4]`; full logical-length storage is
the documented P1 repair. CUDA already requests length+1 shared floats.
pScan still runs strides strictly below blockSize, not below its input
length: a 512-value input with blockSize256 intentionally preserves the
source's partial-window result. The standard has three bScan passes
(33554432,131072,512), followed by pScan on **two** block sums.

Random initialization remains seed123 and the original float cast of
`256.0*rand()/(RAND_MAX+1.0)`. Non-power-of-two lengths round upward before
initializing the whole rounded input; blocks clamp to length/2 as originally.
Invalid/unsafe lengths and non-power-of-two blocks are rejected explicitly.
Integer hierarchy sizing avoids floating sizing/offset overflows.

The native check retains original left-fold FP32 reference, FP32 norm
accumulation (indices1 onward), and strict norm ratio < .001. Nonfinite
inputs and overflowing norm accumulations fail explicitly. FAIL now returns
nonzero instead of the source's silent-success exit. Timings cover every
requested hierarchy repetition, excluding setup/initialization/verification.

Original AMD redistribution notices remain in main.cpp/scan.h (legacy
Windows-1252 notice bytes normalized to UTF-8). GPU execution is unavailable:
validation is a read-only original OMP/CUDA source audit and independent
host numerical verification, not a measured GPU match.

Optional `SCAN2_CAPTURE=new-file` saves the genuine rounded input, original
left-fold CPU reference, every final hierarchy output and block-sum field,
and the entire top scan after timing. Exclusive creation and write/close
failures are checked. No production tree or original input/defaults change.

`./accuracy --capture new-file` checks all saved values with the independent
descending FP32 operation oracle, and every final prefix with an exact-wide
positive-sum error bound. It independently reconstructs every seed123 glibc
draw and integer IEEE rounding projection, and checks the original strict
0.001 native comparator. `./accuracy --small` and standalone CTest run only
bounded fixtures; default `make check` still includes the original full length.
Reduced-repeat receipts do not imply another full-standard execution.
