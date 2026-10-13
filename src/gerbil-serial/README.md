# Gerbil serial CPU reference

This plain C++17 implementation counts every length-k DNA substring from the
source input formats. It uses one CPU thread, sequential ranked-minimizer
partitioning and sorting, and bounded-memory disk merges. Counts, not timings,
are the reference result. No accelerator runtime, OpenMP, SIMD intrinsics,
authored templates, or parallel workers are used.

Build and run:

```
make
make dataset
make run
make accuracy
make smoke
```

`make run` preserves the CUDA Makefile's exact standard arguments:
`./gerbil -i -g ERR164407.fastq.gz tmp out`. The compatibility flag `-g`
prints an honest CPU-execution notice on stderr. `make smoke` is separate
and uses temporary synthetic fixtures solely for testing.

Host dependencies are g++, zlib, and the libbz2 runtime. This Linux environment
has libbz2.so.1.0 but lacks bzlib.h and the unversioned development symlink;
the source therefore declares only the public opaque high-level C ABI and
links the versioned runtime. On other systems override `BZ2_LIB=-lbz2`.
Standalone CMake builds are also supported.

The exact README/ENA dataset is:

- URL: https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR164/ERR164407/ERR164407.fastq.gz
- Size: 76,311,859 bytes.
- MD5: `7805f4b27ca80ffb23fa984f584f5b0d`.
- SHA256 observed: `6480751f5caf129f5d99b52e2b260b6bf6cc17470b46f756585585820d65371f`.
- Metadata: https://www.ebi.ac.uk/ena/portal/api/filereport?accession=ERR164407&result=read_run&fields=run_accession,fastq_ftp,fastq_md5,fastq_bytes&format=tsv

The fetch helper refuses checksum/size mismatches and never substitutes data.
There is no gerbil DVC pointer. Gzip is decoded as a stream; there are no archive
paths to extract. This checkout's verified dataset is in the private gerbil log
directory and linked here; `make dataset` verifies that link or downloads a fresh
copy if it is absent. Data, binaries, and output are ignored locally.

Use `./gerbil -h` for the CLI. Defaults are k=28, threshold=3, normalization
enabled, 512 bins, and auto m. `config.h` actually supports k=8..135, despite
the upstream README's 136 claim. All source options (`-k -m -f -l -t -e -d
-i -g -o -x -v -s -h`) are implemented. `-t` preserves source validation
and is a compatibility parameter; execution remains serial. Source `-o`
values other than `fasta` and `none` select `gerbil` binary output.

Supported inputs are `.fastq`/`.fq`, `.fasta`/`.fa`, and `.ml`, with `.gz`
or `.bz2` compression, as well as directories and `.txt` lists of paths.
The source dispatches raw line reads by `.ml`, even though its README says
“staden.” Newlines may be LF, CRLF, or CR. Wrapped FASTA and FASTQ sequence
and quality lines are supported. Input bases are case insensitive; unknown
bases break a k-mer. Read boundaries are never joined. Malformed records,
truncated compression, failed I/O, corrupt bins, or count overflow produce
nonzero exits; there is no unconditional PASS print.

Normalization chooses the lexicographically smaller of a k-mer and its
reverse complement with A<C<G<T. Counts are uint32_t, with exact integer
comparisons (no floating tolerance is needed). Binary output matches
`KmcBundle::add`/`KmcWriter`: one counter byte below 255, else 0xff plus four
**little-endian** count bytes, followed by ceil(k/4) packed bases, high bits
first, with zero padding. This follows the actual code, rather than the
README's big-endian example. FASTA output is `>count\nsequence\n`.

As in the source, `<temp>` is a **literal filename prefix**, not a directory
automatically created by the program. For a directory, create it first and
include a trailing `/`. `tmp` in the standard command creates `tmptemp0.bin`,
etc. and `tmpbinStatFile.txt`. Intermediate super-mer length headers, packed
bases, 32 KiB blocks, and seven-column bin statistics match the source format.
`-x 1` leaves those files; `-x 2` consumes them with the same k/m/normalization
and bin count supplied by the caller, as upstream requires. `-x b` leaves
statistics after counting. `-x h` writes the 512-bin histogram (counts >=512
in the overflow bin) under the temp prefix, as the actual source does.
Existing phase-one bins/statistics are refused instead of silently overwritten.

Reference-specific differences:

- Source thread pipelines and probing/failure queues are replaced by sequential
  extraction and sort/merge counting. Every key's counts across spill chunks
  are merged before applying the threshold. The 64 MiB sort buffer is capped
  by half the `-e` budget. Phase-one bin buffers require at most 128 MiB at
  4096 bins; sequence/rank storage is additional. Like upstream, `-e` controls
  working buffers rather than imposing an OS memory limit. Extremely long
  individual sequence records may require additional storage.
- The source minimizer ranking and pyramid bin assignment are retained. Adjacent
  windows with the same bin share their overlap, split at 513 windows. Super-mer
  grouping, block occupancy, bin processing order, run counts, and verbose
  partition statistics may differ from the threaded pipeline. Decoded output
  key/count multisets are the contract; byte order of records is not.
- CPU/GPU statistics report all work on CPU and zero work on GPU. `-s` reports
  system capabilities without launching any threads. Help is condensed.
  Memory usage reports measured process peak RSS instead of upstream's
  preallocation estimate. Timings use steady_clock and cover each entire phase,
  including its I/O, allocation, and computation, as Application.cpp does;
  phase-two statistics and histogram writes remain outside its timer.
- Counts exceeding UINT32_MAX fail explicitly instead of silently wrapping or
  colliding with GPU lock sentinels. Output/input or output/intermediate aliases
  are refused. Parser errors fail explicitly instead of reproducing upstream
  undefined behavior. Histogram storage is zero initialized (the GPU helper
  initializes a local array rather than its member array).

`tests/oracle.py` independently counts literal ASCII substrings and reverse
complements; it does not use production packed keys, minimizer tables, bin
files, or sort code. Standard checking partitions only the oracle data by
CRC32 to bound Python memory and compares every decoded output record exactly,
rejecting duplicates and bad binary padding. Smoke checks cover boundary k's,
all formats, thresholds around 255/512, invalid inputs, separate phases, lists,
directories, and forced external merging. `GERBIL_SERIAL_SORT_BYTES` is a
test-only buffer cap that changes chunking, never input or results.

Verification evidence and unavailable CUDA details are recorded in
`../../.porting-state/porting_logs/gerbil-serial/manifest.json`. The existing
CUDA tree was inspected and checked read-only. It cannot be built here:
`nvcc` and the bzlib development header are unavailable. The repository
coverage helper would clean/rebuild the CUDA tree and only compare stdout
shape, so it was not executed; full integer output comparison is performed
by the independent oracle instead. GPU cross-model verification remains
unavailable, and is not claimed as passed.
