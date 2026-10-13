Plain C++17 serial reference derived from `../lzss-cuda/main.cu` and `utils.h`.

Build with `make`; run the unchanged standard invocation with `make run`:
`./main -i QCLOUDf48.bin.f32.errctrl.1e-3`. The optional `-n` repeat count
defaults to one, and `-h` prints the original help. `make check` performs an
independent exact encoding/decoding comparison on the full standard input
and 51 deterministic edge cases; `make smoke` runs only those edge cases.

The exact 50,000,000-byte quantized QCLOUD dataset is documented at
https://github.com/hpdps-group/ICS23-GPULZ and fetched from upstream revision
`314d6cfcfc6c8dbd5ee173859b672528f29d31ab`. Run `make fetch` to download
the direct binary and validate `dataset.sha256`. Its upstream Git blob hash
is `84f5fcedaa0eff7eac6cb91e86635a7ea2e5646a`. There is no archive to extract.
The downloaded dataset and executable are ignored by Git.

Input symbols are native-endian uint32_t, including all floating-point bit
patterns without interpreting them as floats. Symbols are compared exactly.
Zero padding completes 2,048-byte blocks. All three compression stages and
both inter-block exclusive scans are retained; decompression checks the whole
padded output. The search intentionally preserves CUDA's mismatch-consuming
window walk and earliest tie selection, rather than using a generic LZSS
longest-match encoder. `oracle.cpp` independently emits tokens directly and
compares flags, offsets, compressed bytes, and decoded bytes exactly.
The printed compression ratio uses the default tolerance
`1e-3 * max(1, abs(expected))`; integer and byte checks require exact equality.

Compression and decompression use separate steady-clock timed regions and
execute every requested repetition. Input I/O, allocation, verification, and
optional dump I/O are outside those regions. The original throughput formula
and `GB/s` label are retained (the formula is actually MiB per millisecond).
Normal stdout retains the original three lines; successful verification is
silent, while a mismatch prints the original failure labels and exits nonzero.
`--dump PATH` adds a verification-only artifact containing four native uint32
lengths, two offset arrays, compacted flags, and compacted data.

Safety deviations: empty files, partial uint32_t symbols, input too large for
32-bit offsets, missing files, invalid arguments, and nonpositive repeats are
rejected instead of reproducing undefined source behavior. Failed reads/writes
and malformed token streams are errors. RAII replaces manual device/host
allocation and the source's mismatched delete. A sequential exclusive sum
replaces the tree/CUB scans without changing their integer results.

Standard result: compression ratio 11.5429, 24,415 blocks, 175,749 flag
bytes, and 3,960,580 compressed data bytes. Full input and padding round-trip
exactly. CUDA execution comparison could not run because nvcc, the referenced
HPC SDK, and an NVIDIA device are absent; this limitation is recorded in the
per-benchmark manifest. No CUDA source or shared tracking files were changed.
