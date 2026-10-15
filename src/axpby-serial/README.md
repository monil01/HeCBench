# axpby scalar multi-tensor reference

The original Make argument1000 is the **number of tensors**, not iterations.
All13 chunk sizes256 through1048576 execute once each, with the original
labels and complete host CPU verification. There is no warm-up. Tensor lengths
and values are generated in the exact source order: srand123, draw length,
draw ALL x elements, then ALL y elements. The old interleaved draws and16-
tensor workload were incorrect. Standard a=b=1, float values are integers
below1049600, so every source/independent sum is exactly representable.

The original depth3,float-only metadata instantiation is spelled out as a
plain struct:48tensor slots,320block slots, same flush triggers and carry of
the final partial tensor. Each block runs all512 logical lanes, ILP4, and both
original paths: aligned adjacent four-word packets, or strided guarded
load/compute/store phases with zero-filled inactive registers. Finite masks
(-1,0,1) and sticky diagnostic writes remain; the flag never skips arithmetic.
No new templates, SIMD, threads, result cache or generic tensor-only loop is
used. All13 calls are opaque in a separate TU/noLTO. Work counters count source
logical operations (including guarded-path inactive arithmetic), not machine
instructions; counter overhead is inside the CPU timer, not a GPU timing claim.

P1: four scalar components replace device aligned_storage packet aliasing;
observable float values, addresses, lane maps and paths are preserved without
claiming literal undefined C++ aliasing/device compiler behavior. The original
uninitialized, unobserved noop buffer is explicitly initialized0. Default
finite inputs leave it0; controlled nonfinite/sticky/mask behavior is checked.
Canonical separate FP32 multiply/add is used, without FMA; default integer
sums are exact regardless. No measured accelerator bit parity is claimed.

`AXPBY_CAPTURE=path` writes an exclusive new actual frame;
`AXPBY_COMPARE=path` compares every actual input/output/work byte to an existing
frame. Neither feeds production. First actual outputs are raw, not expected
values. Every later chunk's entire actual output is compared against that
actual canonical frame before appending its work/native ledger. Input arrays
are readonly. CPU gold is separately recomputed over all words on every case.
Capture and source verification are outside timing. The original seed1000
forecast has519866146words and6238406544capture bytes, approved7GB; no raw
intermediate state is omitted by sampling. Lossless reference to first output
is used only after full actual comparison, never as a production shortcut.

Host-endian format: uint64magic0x4158504259413031,uint32tensor_count; for each
tensor, uint64length,uint32actual address-alignment nibbles(x,y,out), then all
FP32 x and y words. Then all first actual output arrays, followed by13ledgers
of six uint64 work counts(launches,blocks,lanes,valid,arithmetic,packets) and
three uint32(chunk,noop,native). `accuracy --standard frame` requires1000
tensors, verifies ALL source RNG words via an independent31-word recurrence,
ALL outputs via the original CPU expression and independent integer IEEE754
encoding of exact x+y, and every metadata/path work receipt. Controlled fixtures
poison output before each chunk to detect skipped stores and exercise full/mid-
tensor flush, aligned/unaligned/tail packets, guards, dyadic affine math, empty
tensor lists and finite masks. Full-artifact SAN is not another full native.

Valid zero-tensor runs retain the source's13empty cases. Negative/malformed/
overflowed counts, allocation/IO/nonfinite/numerical failures return nonzero.
No arbitrary small-input cap is introduced. The original notice is retained
locally without a new license grant. No sibling sources or GPU headers are
required to build this plain C++ reference.
