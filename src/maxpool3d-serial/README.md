# maxpool3d serial reference

The original OMP numeric body and its CPU verifier are retained as separate
plain-C++ local functions. Despite the name, this is **independent 2x2 pooling
within each image**, stride2, not depth pooling. Output dimensions floor each
spatial input dimension; odd trailing rows/columns are unused. The initial
maximum is zero, so arbitrary all-negative fixtures produce zero rather than
a negative maximum. `make run` restores the exact original and YAML workload:
`2048 2048 96 100`. All100 physical calls execute the original nested loops
in an opaque separate translation unit, without LTO/fast-math. There is no
warm-up, output reuse shortcut, explicit SIMD, parallel runtime or template.

Input is unchanged: `srand(2)`, one `rand()%256/float(255)` per element in
image-major order. Native comparison is original exact byte equality to the
separate original CPU verification loop. The independent checker verifies
every input code against a separate31-word glibc additive RNG recurrence,
then checks every output against an integer 2x2 order statistic. Its rational
normalization error bound is3e-8 for all256 representable source codes, below
the runbook fallback1e-3. This does not change the native exact criterion.
Known asymmetric images, all-negative inputs, images/odd boundaries, guards
and all256 normalization values are tested independently.

`POOL_CAPTURE=path` losslessly records ALL actual input, native gold and final
production words. Each byte identifies an exact source FP32 dictionary word
`float(code)/255`, only after checking each actual word bit-for-bit; values
outside that dictionary fail capture. `POOL_COMPARE=path` compares every
newly computed actual byte to an existing frame and never supplies production
input/output. The variables are mutually exclusive. Host-endian header has
six uint32 fields: magic0x504f4f4c, version1, width,height,count,repeat. Then
come input, gold, production dictionary bytes, in their actual flat order.
The original full frame has603979800bytes for402653184input words and two
100663296output arrays. It retains final outputs, not100 overwritten output
snapshots; every real production call is retained in the work, not cached.
CMake executes all100 original calls before comparing the complete frame.
`accuracy --standard frame` requires the original full header and checks all
fields/source/math. Full-artifact SAN validation is distinct from100 native
SAN iterations. Capture and verification are outside the timed region.

Strict positive parsing and signed-source-index overflow checks replace
undefined malformed/overflow domains. Empty output dimensions for width or
height1 remain supported; allocation gets one byte instead of relying on
malloc(0). Allocation/IO/nonfinite/numerical failures return nonzero. Output
labels and timing regex remain compatible with metadata. No GPU tools are
used and no GPU bit-parity or performance claim is made. The original license
is copied locally; no source files outside this serial directory are needed.
