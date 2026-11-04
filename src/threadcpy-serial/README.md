# Threadcpy — approved defined-tail serial reference

Original OMP standard: `./main 100`, fixed N=1024*1024*256+2, intN/short2N/char4N,
each packet width1/2/4/8/16. EACH case executes100packet warmups,100baseline calls,
then100packet calls:4500physicalcalls total. No workload reduction/caching.
Bounded optional `[elements]` is for diagnostics, not the original standard.
Baseline is retained from preferred OMP driver; CUDA-only driver lacks it and
would execute3000calls. This hybrid intentionally preserves EXTRA original OMP
baseline work, not a claimed literal CUDA driver transcription.

## Explicit approved P1 safety exception

OMP packet loop shadows length n with team index n; its remaining/tail bound is
wrong. CUDA fixes shadowing but also omits index>=n guard: size_t remaining=n-index
wraps for excess finalblock lanes and accesses beyond allocation. Bounded literal
CUDA n2/vec1 ASAN reports heap-buffer-overflow, and index proof shows ALL15 original
shapes affected. Coordinator explicitly approved the memory-safety-only repair.

Production uses original256-lane block/packet mapping with `index>=n` guard BEFORE
subtraction. Valid tails copy only existent components. A full original data_t
packet is loaded into a local scalar packet before stores, avoiding invalid host
reinterpret/lifetime/alignment assumptions. No authored SIMD/intrinsics/threads/
offload/new template framework; only original templates retained. No padding,
extra RNG or out-of-extent accesses. Valid intended COPY bytes unchanged. This
is a defined-domain projection, NOT literal UB/GPU result/performance parity.

RNG source `srand(19937)` ONCE across15cases; every input uses original
float(rand())/float(RAND_MAX) then integer narrowing. Do not assume allzeros:
rare raw rand values round to float RAND_MAX, producing1. Production precision
and draw order unchanged. Independent audit observes EVERY actual raw draw and
typed input word using a separate glibc recurrence and integer RNE threshold,
not another call to rand or a production replacement RNG. No tolerance applies:
source memcmp preserved, failures nonzero.

All final warmup/baseline/packet outputs are checked BEFORE the next overwrite,
against a complete separate original-source CPU copy and independent coordinate/
typed-bit copy-identity mathematics. Full input/device copies also compared.
Lossless evidence is based on EVERY actual word inspection: typed0/1 dictionary
and actual1coordinates. Stage aliases only after whole-byte AND coordinate-bit
equality; never generated expected data fed to production. Source/defaultnative
checks are exact, with additional laterstage checks, not relaxed tolerances.

Timing excludes setup/capture/checks and includes all actual timed calls. Source
throughput arithmetic/labels retained (source unit label has ms-vs-s quirk), not
claimed accelerator bandwidth. Host ABI int32/short16/char8/FP32 and nearest-even
default rounding are checked. Standalone host Make/CMake; original MIT LICENSE
retained. No GPU execution available, only source/manual CPU+independent math.
