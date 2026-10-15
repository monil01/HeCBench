# Serial GFC-format floating-point data compressor

`make run` retains `./main 255 8 100 2`:255 teams,eight logical32-lane warps
per team,dimensionality2 and100 physical compression calls. Input generation
still writes all67,108,864 binary double values `double(i)` (512MiB),then reads
them back. The standard encodes6,710,886,400 words; it does not cache the first
pass. Shared prefix stages,delta bytes,nibble packing,chunk boundaries and
previous-subchunk prediction are explicitly serialized. Kernel code is a
separate translation unit. Timing covers the same compression calls,not I/O
or validation. Native output retains timing/ratio lines and has no invented PASS.

## Repairs and defined-source policy

The inherited host stub visited only one team/lane. The OpenMP leading-zero
helper also tested bit60 and never terminated for zero. This port uses the
CUDA definition:64 for zero and a full64-bit leading-zero count.

Both benchmark sources left the sign code uninitialized. The modular signed
delta and sign initialization are restored from the
[original GFC2.2 source](https://userweb.cs.txstate.edu/~burtscher/research/GFC/GFC_22.cu).
They operate on integer representations,not floating-point subtraction.
This defines the previously undefined behavior; equality to arbitrary original
register contents is not claimed. The original generated ascending input is
unchanged. Prefix phases perform all reads before writes,matching the canonical
warp-instruction interpretation rather than a host in-place read/write race.

The file format retains the three one-byte geometry fields,little-endian
32-bit original word count,per-chunk lengths and packed payload. A two-byte
magnitude remains stored using three bytes,as required by the original length
code mapping. The source's32-warp scratch and1,024-lane capacity bound the
supported warps/block to1..32; formerly accepted larger unsafe cases are
rejected. The original eight-warps standard is unaffected. Invalid arguments,
allocation failures and failed file writes return nonzero. This format requires
little-endian32-bit int and64-bit IEEE double.

## Validation

The original full100-call standard passed. Every actual input word matched
the authentic generated bit pattern; every compressed packet matched a separate
direct packet-format encoder; an independent decoder reconstructed every one
of the67,108,864 words bit-for-bit. Output is328,813,535 bytes,ratio1.632752.
No floating-point tolerance is involved,including for NaNs,signed zeros and
infinities in the separate bit-pattern fixtures.

`make check` runs282 cases/732,888 checks:zero/all leading-zero positions,
all encoded lengths/signs,IEEE special/raw patterns,predictor dimensions1..32,
partial/empty chunks,all255×8 geometry and32-warps scratch boundaries.
The same suite passed unsuppressed ASan/UBSan and CMake/CTest.
Make,CMake and sanitizer binaries each also executed the original full512MiB
shape for one call;all full compressed files were byte-identical and each passed
134,227,933 source-packet/independent-decoder/input checks. These are not100-call
CMake/sanitizer claims. Forty-five CLI failures,two output failures and allfour
malloc-failure paths were tested. Private smaller I/O adapters are supplementary
guard tests,not the original workload or a configurable production shortcut.

Build with a host C++17 compiler via Make or standalone CMake.
`./accuracy input.bin output.bin` checks every saved word/packet of the generated
benchmark data. No accelerator execution,bitwise GPU schedule or speedup is
claimed. Original source license notices are retained in main.cpp/kernels.cpp.
