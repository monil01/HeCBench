# Serial multi-plan reduction reference

Original DATA_N=33554432, `./main 1000`. The source hardware count is modeled
by logical CPU plans, not real GPUs/threads. The prior serial four-plan default
is retained; source maximum8 is supported with `SMD_DEVICES=1..8`. Original
input splitting (including remainders), source fresh-process rand seed1,
FP32 random conversion and all input draws are retained. Old DATA_N1048576,
repeat10 and omitted transfer stages were not the original workload.

Every iteration executes each plan's input copy,32blocks×256lanes strided
FP32 reduction and partial-result copy, with all plans complete at the
iteration boundary. Each of8192 logical lanes left-folds positions
tid,tid+8192,... with the original boundary condition. FP32 partials are
left-folded per plan; the plan sums are combined in FP32; the original flat
CPU reference is FP64. Strict relative difference<1e-5 is unchanged. No
invented native PASS label: the original reports sums/difference and exit status.
Compatibility GPU-named output strings describe logical source roles only;
this is explicitly a serial CPU run, not measured GPU processing.

Copy/kernel functions are opaque separate no-LTO/noipa calls. Actual kernel
and copy-call counters plus full actual snapshots verify the requested work.
No source calls are replaced with a closed-form sum, input/output cache,
smaller data, extra precision or collapsed repetition. No authored templates,
SIMD intrinsics, threads or accelerator runtime. Standard-library memcpy is
opaque; its CPU internals are not authored vector instructions. Counters lie
inside timing; optional actual-field observation is outside split per-iteration
CPU clocks, so timings are not GPU-comparable.

Source asynchronous independent streams are given a legal sequential per-plan
serialization. All H2D/kernel/D2H and iteration barriers preserve source order.
Ordinary separate CPU vectors replace pinned/device allocations. Unobserved
initial zero filling is outside timing; all logical outputs are overwritten
before reading. The original simpleMultiDevice.h is missing in this repository;
the plain Plan contains only the fields used by the complete original main,
without fabricating GPU stream handles or vendor internal behavior. Original
NVIDIA1993-2015 proprietary/EULA notice is retained in NOTICE and derived files;
no BSD relicensing or additional distribution permission is asserted.

`make`, `make run`, `make check` use host GNU C++17. Standalone/parent CMake
provide simpleMultiDevice-serial/simpleMultiDevice-accuracy. `MAX_GPU=1..8`
selects the supported logical-plan limit. Invalid CLI/nonfinite/allocation/
capture errors fail instead of silently returning success. The default
floating-point environment is FE_TONEAREST; RNG bit mapping is qualified to
GNU libc's fresh-process additive generator, not other libc implementations.

`SMD_CAPTURE=/absolute/new/file` exclusively records all actual input words,
every iteration's actual partials, final plan/global/CPU sums and actual call
counts. `SMD_COMPARE=file` repeats work and FULLY compares actual bytes without
feeding that data to production. Every iteration also FULLY bit-compares actual
input device copies and host/device partial copies before encoding them as
aliases of recorded fields. Not sampled or regenerated from expected RNG.
At default4 plans, full1000 evidence265293852B plus diagnostic1 evidence134348928B
and small builds/logs fit the500MB budget. It retains all1000 partial states,
not every lane's transient accumulator or uninitialized memory.

`./accuracy file` checks every actual input with independent glibc recurrence
and integer ties-to-even conversion. A separately compiled literal source
strided FP32 CPU control checks every partial bit. Independently, every input
is decoded into an exact integer numerator over2^31; uint64 bucket sums
derive exact real partial/global sums with no FP32 accumulation. Every actual
partial/global error must satisfy strict relative1e-5. Original flat FP64 CPU
sum and per-plan/global FP32 folds are also independently bit-checked. These
integer/long-double oracles are not production precision upgrades. Bounded
all1..8-plan odd-size/asymmetric/guard fixtures and sanitizer/CMake/CLI/evidence
negative checks precede the original1000 run. Native CMake/SAN work may be
bounded with full actual artifact validation; no full1000 sanitizer claim.

Modified2026-10-15 from read-only simpleMultiDevice-cuda. CPU timing, hardware
device discovery, GPU stream/memory-order and vendor-runtime parity are not claimed.
