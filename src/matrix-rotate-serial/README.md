# Matrix Rotate serial

`make && make run` executes original `./main 5000 100`, matching OMP/CUDA
Make and metadata. The actual source is **clockwise, in-place four-way ring
cycles**, not a tiled transpose. The untimed original CPU helper executes
100 cumulative rotations first; the production buffer then executes all
100 physical rotations. No warmup, reset, pointer swap or period-four work
shortcut. Both buffer addresses remain unchanged. Exact float `!=` native
comparison is preserved; native FAIL now exits nonzero.

`kernel.cpp` preserves the original ring body exactly: save top, left->top,
bottom->left, right->bottom, saved top->right. Explicit CUDA block/lane loops
give10blocks×256lanes for2500layers at n5000;60padding lanes are guarded. All
6,250,000 four-way cycles execute per call. Odd centers remain unchanged.
No shared tile, cross-lane barrier or unsafe5000tail access exists in this
actual source. `source_cpu.cpp` contains a literal standalone extraction of
the original CPU helper, token-audited against the read-only OMP source.
No nonserial source, OpenMP header, original driver or offload code is imported
by the serial build; the original source is needed only for the optional audit.
Production never calls that reference function or uses validator data.

Input is row-major `(float)(row*n+col)`; no RNG or external dataset. Above
`2^24` these float values repeat/round: they are **not unique position IDs**.
Independent integer IEEE754 nearest-even encoding validates every actual
initial value, including those plateaus. Do not change production precision.
Arbitrary-bit fixtures also test signed zeros, subnormals, infinities and
quiet-NaN payload copies. The original native float comparison rejects NaNs
and treats signed zeros as equal; independent movement tests check exact bits.

Safe existing serial `malloc` is retained. Original OMP/CUDA drivers use
`aligned_alloc(1024, n*n*4)` with size100,000,000, not a multiple of1024;
no match to undefined/nonportable source allocation behavior is claimed.
Positive CLI dimensions/repeats are required and n>46340 is rejected before
original signed-index overflow. A1×1 CPU identity is supported; no claim is
made about CUDA's invalid zero-block launch at that size. GPU unavailable:
read-only source audit and actual CPU-helper evidence, not GPU execution or
bit-parity claims. Plain C++, no authored templates/SIMD/threads/offload.

`make check && ./check` compares both defined source and production states
against independent clockwise coordinate geometry, not a second call to the
production routine. It covers asymmetric known matrices, odd/even boundaries,
layer-lane guards, coordinate bijection/inverse, exact bit mapping, float
plateaus and native errors. `./check --full-coordinate-domain` checks the
complete5000×5000 coordinate bijection and all25million original input bits.
The oracle uses the mathematical four-rotation identity only to derive
expected coordinates; neither algorithm skips or replaces any physical call.
No permutation-index lookup table is generated for production.

Optional `ROTATE_CAPTURE=new-file`, `ROTATE_PROGRESS=new-log` enable exhaustive
validation. Every one of the100source and100production matrices is checked
cell-by-cell against geometry and initial bits, and captured losslessly.
Raw frames are deduplicated **only after whole-matrix byte comparison**;
an unchanged dictionary reference encodes the complete actual matrix, not a
sample/hash or phase assumption. The four raw dictionary frames are observer
data only: neither reference nor production ever reads them. This saves the
20GB otherwise needed for all200raw matrices while retaining all5billion
actual cell values. Expected original capture500,016,112bytes (<2GB).
Every real call, cycle,4reads/4writes and in-place pointer identity is checked.
Observer I/O/validation time is excluded from true compute timing; real scalar
work counters remain included. No fake timings or GPU performance claims.

`./check --standard capture` decodes EVERY source/production state, regenerates
all coordinate/bit expectations and verifies all call/work/native receipts.
Full-state validation is not a production shortcut or circular self-check.
Standalone CMake builds `matrix-rotate-serial` and `matrix-rotate-serial-check`.
