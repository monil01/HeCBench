# DXTC2 serial reference

Plain C++ translation of the complete source DXT1 block compressor. Build with
`make` or standalone CMake. The parent includes `kernel.cpp`; compile only
`main.cpp`, `block.cpp`, and the unchanged host SDK `../boxfilter-sycl/shrUtils.cpp`.

The original standard is BOTH commands, with 100 full compressions each:

```
./main data/lena_std.ppm data/lena_ref.dds 100
./main data/teapot512_std.ppm data/teapot512_ref.dds 100
```

`make run` runs exactly these commands. Input and generated DDS files live in
ignored `data/`, never in another backend. Copy the four original primary inputs
from `../dxtc2-sycl/data/` into `data/` after verifying these Git blob identities:

| File | Primary Git blob |
| --- | --- |
| lena_std.ppm | 18647f88660ca2d2b117bfde9dd3b3feef5ef0d0 |
| lena_ref.dds | 762801e4d5e59484b3ea215db621fb864544e20f |
| teapot512_std.ppm | 565726cc7b0222fa6b08590d8e35350c1be64f6c |
| teapot512_ref.dds | b55e33181ca97190a55cee9bb14d0c8bf31e681c |

Do not use existing `*_std.dds` files as expected output: they are generated
artifacts. The program writes its own `*_std.dds` beside each owned input PPM.

All64 logical lanes, source16-color PCA/sort,992 four-color and160 three-color
candidate evaluations per block, lane-local best choices, strict-less global
minimum and RGB565/index packing execute for every actual4x4 block each repeat.
Source covariance and color butterfly sums are barrier-separated. The invalid
OMP block-count expression is corrected to CUDA's `(width/4)*(height/4)`; no valid
image work is omitted. Equal lane errors use the source reduction tree's
bit-reversed priority, not a flat lowest-index tie rule. Source3-color coefficient
tables and approximate endpoint expansion constants are retained as written.

The source field called `RMS` is actually sequential FP32 summed decoded RGB
squared error divided by `width*height*3`, WITHOUT a square root. Its original
threshold is `0.02f`. Failure returns1 (CUDA semantics); original OMP printed FAIL
but returned0. Source FP32 math/order is retained with contraction disabled;
no promoted codec, authored SIMD/concurrency, cache or reference-as-production.

`make check` performs full-image source CPU byte comparisons plus independent
format/PCA/evaluation/packing/rounding/error checks. The separate diagnostic
`source_cpu.h` compiles actual unmodified OMP scalar bodies, adapting only their
logical scheduling. It is NOT included by production. Checks need generated
native DDS artifacts from a prior run. GPU runtime equality is not claimed:
stored reference decompression checks and read-only source audits are distinct
from running a GPU. Native output bytes may differ from stored reference while
the unchanged decoded-image error criterion still passes.
