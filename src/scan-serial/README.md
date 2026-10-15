# Serial scan reference

Build with `make`, run the original standard with `make run`:
`./main 268435456 100`. This performs both padded and unpadded source
Blelloch exclusive scans for block sizes128,256,512,1024,2048 and char,short,
int,long, with two outer passes and100 physical kernel calls per variant.
All N/2 logical lanes, loads, upsweep, root clear, downsweep and stores remain.
Four ordinary overloads in scan_kernels.cpp keep kernel calls separate from
the original driver templates. No parallel/offload runtime is required.

Input retains srand(123), rand()%5+1 and original rounded-up blocks. Scans
restart at each block; this is not a global prefix over the entire input.
Char narrowing retains the host signed8-bit modular behavior, not a portable
claim for every platform. Default int/long values and block sizes do not
overflow. Unsupported arbitrary signed-overflow inputs are not certified.
Fixed4096-element stack storage holds only source-addressed active cells.
Original source allocation leaks are repaired and invalid sizes rejected.

The full standard completed all2,147,483,648,000 output writes. Every final
variant field, including the timed outer pass, passed original sequential CPU
gold plus independent wide-integer/modular prefix checks:80 complete arrays,
21,474,836,480 actual output values,40 PASS labels and40 timing lines.
`SCAN_AUDIT=1` enables these extra checks outside the original timed regions.
Without it, the original verification/timing output contract is retained.
The original native FAIL-return0 behavior is retained; rely on labels and
audit failure exits, not exit0 alone.

Supplementary accuracy.cpp covers420 fixture cases/3 repetitions with
3,999,744 checks, also clean under AddressSanitizer/UndefinedBehaviorSanitizer.
Make,CMake and sanitizer driver checks cover eight boundary shapes1..4097,
not the full268-million-element100-repeat sanitizer/CMake standard. Read-only
OMP/CUDA control-flow comparison plus executed original CPU gold are used;
no measured GPU parity is claimed. No tolerance/precision/workload reduction.

Example fixture build:
`g++ -std=c++17 -O2 accuracy.cpp scan_kernels.cpp -o /tmp/scan-accuracy`
then `/tmp/scan-accuracy`. CMake is standalone host C++17.
