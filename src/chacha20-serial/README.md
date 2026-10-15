# Source-faithful scalar ChaCha20

`make run` preserves original `./main 100000`. Each physical repetition clears
all256 result bytes, launches one logical team with256 lanes, decodes the
32-byte key,8-byte nonce and256-byte reference keystream with source striding,
then runs the source cipher on lane zero. No RNG/data download is involved.
The fixed key is00..1f and nonce00..07. Each repetition reconstructs state with
counter0, performs four64-byte blocks (20 rounds each), and ends counter4,
position64. Repetitions are not cached or replaced by a precomputed vector.
Kernel and driver are separate objects, without LTO, so each native loop
iteration calls the kernel physically. Default stdout remains the original
average timing line and exact `PASS`/`FAIL` bytewise check.

This is the ORIGINAL64-bit counter/64-bit nonce variant. State words0..3 are
the source constant,4..11 the key,12..13 the counter,14..15 the nonce. Ten
column/diagonal double rounds, source rotation amounts16/12/8/7, feedforward,
little-endian packing, uint32 addition wrap, counter carry and both block
output overloads plus incremental bytewise cipher are retained unchanged.
There are no alternate source kernel variants, manual vectors, authored SIMD,
templates, threads or offload. Builds also disable automatic loop/SLP SIMD.

## Explicit safety/source-race qualifications

Original OMP/CUDA code has no synchronization between cooperative key/nonce
decode and lane-zero cipher reads. Serial completes all256 decode lanes before
lane-zero consumption, preserving intended deterministic fixed-vector
semantics rather than emulating an undefined source race. Unused lookup slots
are initialized, used source mappings (all26 alphabet entries included) remain
unchanged, and table indices are unsigned bytes. Packing explicitly converts
bytes to uint32 before shifting, preserving all source bit patterns. Invalid,
nonpositive or overflowing repeats fail safely; native mismatch/evidence I/O
failure now returns nonzero instead of source's unconditional success status.
Successful valid source workload/output is unchanged. This benchmark is not
a hardened cryptographic API; full64-bit counter wrap is modeled and tested,
not recommended for real-world key/nonce reuse.

## Accuracy evidence

`accuracy.cpp` compiles the original OMP cipher header read-only with only class
symbol renames and ignored offload pragmas (`source_cpu.h`); this is explicitly
source comparison, not independent math. The separate `math_oracle.h` uses
masked uint64 arithmetic, multiply/divide rotations, matrix row permutations,
and inverse operations; it calls no production cipher functions. It checks476
key/nonce/counter/length cases,8 whole cooperative decoder launches, all byte
values/rotation widths, source final state/keystream, full32/64-bit counter wrap,
fragmented tails/zero lengths, nonzero plaintext roundtrip, and inverse20-round
permutation/quarterround. Known fixtures use RFC8439 sections2.1.1,2.3.2 andA.1:
https://www.rfc-editor.org/rfc/rfc8439.html . The IETF block fixture is used only
via explicit identical16-word state mapping: source counter0x0900000000000001,
source nonce0000004a00000000; this does NOT change the benchmark's nonce API.

`CHACHA20_EVIDENCE_DIR` optionally records actual final raw inputs, decoded
reference, cipher,16 state words,64 last-block bytes and counts. File I/O is
after timing. Last-repetition state copying is inside the kernel and is a tiny
optional diagnostic overhead; reported timing is qualified, not a pure
unobserved baseline. The standard evidence validator compares every256 result
byte, all inputs/state/last-block values to original source and independent
math. No GPU runtime execution is claimed. Exact integer tolerance is zero.

`cmake -S . -B BUILD -DCHACHA20_BUILD_TESTS=ON` builds both host targets.
`check.py` covers actual driver CLI/output and final evidence schemas. Durable
native exits, runtime, hashes, SAN/build/source-audit/math logs and manifest
are under `.porting-state/porting_logs/chacha20-serial/`. Root reviews/commits;
no global state or other port is edited by this worker.
