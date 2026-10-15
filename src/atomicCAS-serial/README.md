# atomicCAS: selected scalar serialization

CUDA is the authority; no OpenMP version exists. The original NVIDIA 2010
proprietary notice in `main.cu` is retained in derived production files. This
port does not grant additional rights to that code.

`make run` runs **10000** physical Min/Max kernel calls for each of U64, S64,
F64; Add deliberately runs **once** per type, exactly as the source. Every
call visits 1024 blocks × 256 lanes in ascending block/lane order. The three
original kernel templates and three host templates are retained. No result
cache, aggregate replacement, new template framework, atomics, concurrency,
offload or authored SIMD is used. Host LP64, 64-bit two's-complement integers
and IEEE binary64 are the selected source ABI.

`cas.cpp` is an opaque, separately compiled, non-LTO load/compare/publish
backend. The helpers retain initial read, conditional numeric branch, bit CAS,
retry and return-old semantics. `memcpy` representation transfers replace
CUDA intrinsics and original double-add alias loads (P1). GPU concurrency,
hardware memory ordering, performance and undefined-alias compiler parity are
not claimed. NaN Min/Max comparisons are unordered: they do not publish.
Equal numeric signed zeros preserve the stored sign; Add retries compare
integer words, so a NaN cannot cause an equality-based infinite loop.

Source initialization includes **positive DBL_MIN** for F64 Max. Source
predicates use exact equality, with no new tolerance. Standard sums are
34359869440, safe in S64 and exact in F64 (every integer prefix below 2^53).
Out-of-domain overflowing signed Add is not redefined as modulo arithmetic.
Unsigned Add remains defined modulo 2^64. Invalid arguments, allocation and
capture I/O failures return nonzero; source numerical FAIL now also returns
nonzero rather than the original unconditional success exit.

Optional `ATOMIC_CAS_CAPTURE=/path/file` writes 752 bytes outside timed
regions: 4 native-endian U64 header words (magic 0x4341533030303031, bound,
repeat, 9 phases), all 9 initial host words, nine `Phase` records in
Min U/S/F, Max U/S/F, Add U/S/F order, and all 9 final host words. A phase
records type/op/calls/bound and host-before/copy-in/device-after/host-after.
Host arrays use U[3], S[3], F[3] order. Uninitialized unused device slots
are never read or captured.

Build with `make` or standalone `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`.
`make check` runs bounded full-geometry tests, not the original standard.
It mechanically adapts the original CUDA source in a private test TU,
compares every actual captured word with full source replay, and independently
checks wide integer sum/extrema and controlled arithmetic/bit fixtures.
Retry and coverage tests use alternate test-only backends; main never links
them. ASan/UBSan, CLI, allocation/I/O failure and corruption guards are included.
No GPU is required for these checks; literal GPU execution is not claimed.

`standard.py` is the guarded foreground full lifecycle: Make 10000 followed
by independently built CMake 10000, each followed by every-call source replay
and independent mathematical checks. It refuses a second launch if its durable
start marker exists. Root owns review/commit and any frozen run handoff.
