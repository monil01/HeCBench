# Serial String Search

`make run` executes the original whole-file search for
`clEnqueueNDRangeKernel`, physically repeated 20,000 times. `fetch_data.py`
recovers the original DVC archive into ignored `data/` and verifies archive
and payload hashes. The original relative source path remains accepted;
only that exact missing default path falls back to the identical owned input.

The production kernels retain 256 logical lanes and 131072 candidate positions
per group, distributed pattern loading, and all source queue phases. The
single-byte naive path and two-byte/eight-byte/remainder load-balancing path
are separate. Every stack publication/pop/result phase completes across all
lanes before the next phase. Ascending lanes define an allowed atomic
linearization; raw GPU arrival order is not claimed. All hits and per-group
counts, not raw atomic ordering, determine the original sorted verification.
Kernels occupy a separate translation unit; no default LTO or repeat caching.
The independent original CPU Boyer-Moore-Horspool reference is retained.

Default valid pattern lengths are 1 or 17..32. This makes explicit the fixed
32-byte local pattern bound missing from the original parser. The optional
source no-second-filter helper supports 2..16; default CLI filtering remains
as originally enabled in StringSearch.h. Byte folding remains source ASCII
folding; CPU ctype calls safely convert signed pattern bytes to unsigned.
Overlapping hit compaction uses memmove. Unused output slots are initialized,
but are neither searched nor emitted by the optional diagnostic dump.

Original output and verification exit convention are preserved: `Failed`
is reported even though original main returns zero. Test harnesses must
require `Passed!`, not exit zero alone. Invalid arguments, allocation/read
and diagnostic-write failures return nonzero. No widened tolerance or
invented PASS line. No GPU execution comparison is claimed.

Build validation independently of production:

```
g++ -std=c++17 -O2 -DSS_PHASE_AUDIT accuracy.cpp search_kernels.cpp -o accuracy
./accuracy
```

The suite compares every result/count to independently implemented KMP and
the original CPU search, including overlap, byte values, group/lane tails,
and dense stacks. Its deliberate dropped-hit negative test prints `Failed`
before the final suite PASS. Sanitizers use the same suite without
suppressions. `SS_SERIAL_DUMP=prefix ./main ...` optionally writes actual
input/pattern/group counts/valid hits after timing and before compaction;
`python3 verify_dump.py prefix.results.bin` checks all fields using Python's
independent overlapping byte matcher. No dump is read by production search.

Full native verification: 707706 input bytes, 22-byte needle, six groups,
36 matches, all 20000 repetitions, original CPU verification and independent
actual-dump comparison. Full-size Make/CMake/sanitized checks exercise both
paths with two repetitions; only the native standard claims 20000 repetitions.
AMD notices remain in all derived sources and the original header.
