# Scatter serial reference

Original standard: `make run` executes `./main 10000000 100`. There is no YAML
test-argument override. Four types INT32/INT64/FP32/FP64, each MUL/DIV/SUM/MIN/MAX:
20 cases, 2000 physical kernel calls, 20,000,000,000 updates per full execution.
Each case reseeds `srand(123)` and draws index `rand()%(n/2)` followed by source
`rand()%2 ? 1 : -1`. Host libc determines RNG; validation covers glibc here.

The original TensorInfo index layout and kernel expressions are retained with
explicit256-lane blocks/ceilgrid, guard, b/k and destination mapping. Original
templates retained, no new template framework. The original seven independent
host/device-projection arrays and all copies remain. Every call resets output
from the identity host buffer outside timing; timed work is the actual indexed
typed scalar reduction, not histogram math, a cache or cumulative shortcut.
Standalone g++/CMake; no sibling includes/offload/threads/atomic builtins/SIMD.

MUL/DIV initialize1, SUM0, MIN numeric maximum, MAX numeric lowest. Empty buckets
keep these exact typed identities. The original ascending source CPU fold is
performed after all calls. The original native one-sided test
`(double)actual-(double)reference > 1e-3` and PASS/FAIL labels remain. Errors
return nonzero. This criterion alone misses negative error, nonfinite values
and some INT64 differences lost in conversion to double; it is not the strict
accuracy evidence.

Outside timing, independent positive/negative bucket counts inspect ALL actual
copied inputs and derive expected raw typed words. Every output word of EVERY
call is compared exactly, as is the complete source CPU reference at the end.
MUL/DIV are exactly negative-count parity. Every SUM intermediate has magnitude
at most bucket occupancy<=10000000<2^24 at the standard, so FP32 is exact as
well as FP64 and both integers. The actual tighter occupancy bound is checked.
MIN/MAX preserve empty extrema raw bits, including INT64 lowest. No changed
precision/tolerance. For custom large inputs whose FP32 bucket occupancy would
exceed2^24, strict proof guard fails explicitly, not silently accepting drift.

Optional `SCATTER_CAPTURE_DIR` names an existing absolute directory. Missing
capture files are exclusively created; existing files are read-only compared,
never used as production inputs. Complete input indices and lossless +/-1
typed dictionary signs are aliased across cases ONLY after full actual byte
comparisons. Output files contain every actual raw-word dictionary and one
lossless bytecode per word; source reference aliases only after whole-byte
comparison. No sampling. For standard data total capture about190MB, within
400MB owned artifact budget. External private checker independently verifies
all RNG draws/indices/signs and reconstructs every typed output with wide bucket
math; bounded fixtures cover strided TensorInfo, partial blocks, all20 cases,
empty buckets, both error signs, nonfinite rejection and INT64 native blindspot.

CLI strictly requires n>=2 and positive int32 repeat; n<=INT_MAX-255 prevents
source int grid arithmetic overflow. Allocation/I/O failures are nonzero.

GPU unavailable: CUDA source read-only audit and canonical ascending serial
projection of atomics, NOT GPU runtime/concurrent scheduling/performance parity.
Atomic CAS retry machinery has one successful update without interference.
Order-independent exactness above applies to the original +/-1 workload, not
arbitrary floating reductions. Timing is serial, not accelerator throughput.
Source is derived from original scatter CUDA/TensorInfo/reducer/atomics; the
original accompanying LICENSE is retained verbatim (including its truncated
final inherited notice). No new license grant is asserted.
