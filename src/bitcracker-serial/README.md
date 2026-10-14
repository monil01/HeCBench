Plain C++17 BitCracker CPU reference (GPL-2.0-only).

Build with `make`, or with `cmake -S . -B build` and `cmake --build build`.
No GPU runtime, OpenMP, SIMD intrinsics, or external crypto library is used.

`make run` preserves the CUDA Makefile's standard command:

```
./main -f ./hash_pass/img_win8_user_hash.txt -d ./hash_pass/user_passwords_60000.txt -b 60000
```

The `hash_pass` target links the existing checked-in CUDA data into this owned
directory. No download, extraction, or regenerated standard dictionary is needed.
SHA-256 checksums of these exact inputs:

```
0c38aa195c8443bf72ec6f9a211ef4a4d622c6c2379a61083c05abdee04df94b  img_win8_user_hash.txt
b92746f0f71ee8ff1bd281a373a8c0151d3a6e72b0d234b53fc5b9addef5e110  user_passwords_60000.txt
```

`make smoke` runs independent known-answer SHA-256 and AES-256 self-checks.
`make accuracy` uses Python hashlib and cryptography (test-only dependency) to
check full 1,048,576-iteration keys, decrypted 44-byte VMKs, complete 16-byte CCM
tags, positive matches, corrupted-tag rejection, batch boundaries, and password
lengths 8, 27, 28, and 55. Three candidates come from the exact standard dictionary.
The remaining positive/negative fixtures are explicitly accuracy tests. A private
host harness also executes the unmodified CUDA SHA/AES kernel bodies with scalar
launch-index emulation. It requires the original source files, not nvcc.
`--probe` prints key/plaintext/tag/match records only when explicitly requested.
All cryptographic comparisons are exact; no floating-point tolerance applies.

SHA compression uses unsigned 32-bit wraparound. Salt/counter schedules occupy
256 MiB and cover every counter. Password bytes are widened by appending zero,
then double-SHA-256 hashed. Each chain hash covers previous digest, initial digest,
salt, and a little-endian 64-bit counter. CCM uses the source's 12-byte nonce,
44-byte payload, 16-byte tag, and no additional authenticated data.

Whole groups of eight candidates interleave independent SHA states using plain
uint32 loops; only the actual salt/counter schedule words are shared. Each
candidate still executes both 64-round blocks for every one of 1048576 counters.
Tail candidates use the original scalar chain. Keys are fresh for each group;
there is no password/result cache, threading or authored SIMD. Authentication,
first-match reporting and full-batch evaluation retain original candidate order.
Independent applied-CLI checks passed 152 exact candidate records against
scalar snapshots, Python hashlib and AESCCM, with two salts, length boundaries,
positive/corrupted tags and tails. Fresh ASan/UBSan integration passed 19 records.
The native compiler can automatically vectorize these ordinary integer loops.

Preserved CLI semantics: `-f`, `-d`, `-b` (default 60000), stdin dictionary `-`,
and source-compatible `-h` failure status. Hash iteration and size parameters are
fixed. The source's advertised positional attack type is not accepted by its
actual parser, and is not implemented here. Password reading preserves `fgets(64)`
and `strlen-1`, including CRLF, long-line chunks and an unterminated final line.

Deliberate correctness repairs: SHA password padding is initialized, avoiding
CUDA's uninitialized/stale pinned buffer contents. A real match reports the first
authenticating candidate; CUDA increments a count initialized to -1 and mistakenly
uses the count as a password index. Malformed input and file errors return nonzero
instead of continuing through dangling pointers or returning success. No `PASS`
is printed by ordinary attacks: a missing password is a legitimate search outcome.

The real computation is timed with steady_clock. Allocation and dictionary I/O
are outside the timed regions, as are probe printing and independent verification.
Every candidate in a batch is evaluated before checking whether to stop, matching
the source kernel's batch behavior. The standard 60,000-candidate CPU run can take
hours; a bounded timeout is a deferred standard verification, not a successful run.

## Completed full-standard validation

The original 60,000-candidate standard run completed with exit 0 in 6813.11 seconds. All candidates were evaluated; `Password not found!` is the legitimate outcome, not a failed self-check. Independent exact cryptographic checks pass; GPU execution remains unavailable.
Earlier bounded timeouts and runtime estimates above are historical; they no longer indicate pending standard validation.
