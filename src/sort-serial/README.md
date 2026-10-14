# Serial radix sort

`make run` keeps original selector3 (64MiB/16,777,216 uint32 keys),100 sorts,
all8 four-bit digit passes and source input i%16. Every sort still performs
the64-region histogram, digit/group exclusive offsets and stable scatter;
even already-sorted inputs and all-zero upper digits are fully processed.
No std::sort, skipped pass or cached output appears in production.

Source unsigned histograms/prefix counts never exceed the element count.
Sequential integer accumulation and cursor advancement exactly replace the
parallel lane/window scans without changing64 region boundaries, offsets,
stable order or input/output buffer swaps. The original penultimate-buffer
order check remains; both buffers additionally require exact full-input counts.

`make check` uses independent stable-digit sorts and full32-bit std::sort on
random/extreme/sorted/reverse/tail data and persistent repeats. These functions
are verification-only. Host C++17 Make/CMake; no authored SIMD, threads or
accelerator dependencies. Malformed selectors/passes/allocation failure reject.
