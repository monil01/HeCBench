# Serial MD5Hash benchmark

`make run` retains `./main 1 4`: translated offload search selector and FOUR
passes for EACH of four source families. Length/base pairs are (7,10),
(5,35), (6,25), (5,70), with keyspaces 10,000,000 / 52,521,875 /
244,140,625 / 1,680,700,000. This is 7,949,450,000 complete candidate hashes,
not the old serial copy's one-pass/one-family cut. All searches enumerate
the entire space even after finding the target; there is no early stop or
lookup/cache. Only synthetic benchmark keys generated internally by the
original public seed12345 are used; no external target/hash files are read.

The original unrolled 64-round unsigned32 MD5 compression/padding and both
search loop bodies remain. Selector0 chooses the original CPU loop; any
nonzero int chooses the flattened OMP loop. There is no GPU/offload runtime
or measured GPU equivalence. Main and core are separate translation units,
without LTO. Default Make/CMake need only a host C++17 compiler.

The source short-message API requires an EIGHT-byte buffer with zero bits
after the selected 0..7 message bytes. A memcpy into aligned unsigned32 words
replaces undefined alias/alignment casts; the original little-endian 32-bit
word ABI is explicitly required. Input geometry/strict argc/integer parsing
and positive passes are guarded; FAIL now returns nonzero. No MD5 round,
candidate order, source random schedule, repetitions or tolerance is changed.

`make check` compares the original unrolled core against an independent
loop-based full-block padding implementation with sine-derived constants,
published empty/a/abc vectors, all65,536two-byte messages and all supported
lengths. Both search paths are exhaustively checked on small controlled
base3 spaces; independent base encoding and glibc RNG recurrence are tested.
MD5 integer results must match exactly. This is an accuracy benchmark, not
a claim that MD5 is suitable for modern cryptographic security.

Optional `MD5_STATE_FILE=/new/owned/path` captures every actual target and
found index, all8key bytes and all4digest words after timing, with complete
family/pass/selector headers. `./accuracy --check FILE 1 4` independently
reconstructs every observable tuple/RNG/index and MD5 digest. For the native
standard there are16 records and1,168bytes. Discarded candidate digests are
not benchmark outputs and are not all recorded; do not confuse the complete
observable-output check with a raw capture of7.9b intermediate digests.
Pristine original host-CPU full search/stdout comparison provides separate
source agreement. GPU data races for multiple collisions are not reproduced;
serial source order retains its last matching candidate. No collision-free
property is asserted for arbitrary external inputs.

The original UT-Battelle license and named-author comments are retained.
