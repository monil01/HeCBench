Plain C++17 serial reference for MPC's LnVs BIT LVs ZE lossless compressor.
Derived from `../mpc-cuda/main.cu`; no accelerator or parallel runtime required.

Build with `make`. Standard `make run` retains the original commands:

```
./main msg_sp.trace.out 1
./main compression.txt
cmp msg_sp.trace.out decompression.txt
```

`main file dimension` compresses raw binary double storage; `main file`
decompresses an MPC stream. Dimensions 1..32 are accepted. Outputs retain
the original binary filenames `compression.txt` and `decompression.txt`.
All operations act on the raw 64-bit patterns, modulo 2^64; no floating
arithmetic, quantization, NaN canonicalization or tolerance is involved.
The format requires little-endian storage and 8-byte doubles, like the source.
Compression resets dimension-strided integer differencing at each 1024-word
chunk, transposes each 64x64 bit tile, differences the transposed words across
the chunk, and stores nonzero words in stable order with 64-bit bitmap groups.
The header stores the original count in its upper 32 bits and dimension/magic
in the lower 32 bits. Decompression performs the exact inverse stages.
Setup/allocation and file I/O are outside measured computation; timing uses
`steady_clock`, retaining the original timing/throughput/ratio labels.
The source has no PASS banner: standard success is the binary file comparison.

The exact standard dataset is available from the repository's documented DVC
remote `s3://hecbench-geekdude/`, object
`files/md5/bb/136e68786cde4485a255d6b9dd6a3c`, accessible through
`https://hecbench-geekdude.s3.amazonaws.com/files/md5/bb/136e68786cde4485a255d6b9dd6a3c`.
The archive is 275049163 bytes, MD5 `bb136e68786cde4485a255d6b9dd6a3c`.
Inspect its member list, verify that checksum, and extract only the regular
member `msg_sp.trace.out` here, with no owner/permission preservation. That
member is 290105856 bytes, SHA256
`bcf0b51289caf381dd13b15d9675a498c45e5b4d31fe554c23f2bb06b8dd5df3`.
The archive already contains raw doubles; the original FPC helper is for the
alternative `.fpc` datasets documented in the CUDA README and is unnecessary
for this exact archive. Dataset and generated outputs are locally ignored.

`make verify` runs the standard round trip and independently checks the
entire compressed stream with a separate streaming row-scatter implementation.
`make smoke` separately uses Python arbitrary-precision reference encoding
to check small synthetic edge inputs; it never substitutes for standard data.
It also emulates the CUDA dimensional shuffle/shared-memory scan for all
32 dimensions and compares it with the sequential recurrence.

Documented safeguards: unsigned 64-bit arithmetic makes the CUDA signed
wraparound/bit-shift intent defined in C++. The output allocation accommodates
all 1024 padded lanes, fixing the source's insufficient capacity for short
inputs without changing compression bytes. The possible unused final payload
delta emitted by CUDA is preserved and validated during decoding. Invalid or
truncated files and output-write failures return nonzero rather than relying
on disabled assertions or unchecked writes. No CUDA comparison was possible
on the verification host (`nvcc` and `nvidia-smi` unavailable).
