Plain serial CPU translation of `../stsg-cuda/main.cu` and `Filter.cu`.
All four stages, both SG branches, spline gap filling, snow handling, source
float/double precision, source coefficients, iteration limits, checksum and
kernel timing boundary are retained. There is no random initialization.

Build with `make`, retrieve the exact public dataset with
`python3 fetch_data.py`, and run the original workload with `make run`.
The fetcher pins HPSCIL/cuSTSG revision
`877fa91b5f2f8886618bb0380cb5627c5653949f` and verifies all 36 TIFF files
against their upstream Git blob SHA-1 values. The input parameter file retains
the original 2001–2018 years, 23 raster bands, `win=10`, `win_year=2`,
`cosyear=0.90`, `sampcorr=0.9`, and `snow_address=1`. Raster dimensions come
from the files (the standard data is 1200×1200). Downloads are ignored by git.

The host TIFF reader accepts uncompressed classic TIFF strips, either byte
order, 8/16-bit samples and chunky/planar storage. It rejects unsupported
encodings explicitly. This implements the dataset I/O formerly performed by
GDAL without requiring a third-party library. `STSG_Test_path` is parsed but
unused, matching this benchmark's CUDA driver, which only prints a checksum.

The source's capped 4 GiB memory formula and resulting row chunk policy are
preserved. The two device-description lines identify the serial CPU and the
original chunk budget. They do not measure physical host memory. Computation
timing excludes TIFF I/O, allocations and final checksum generation.

Defined-behavior repairs: reference scratch uses independent, sufficiently
large per-pixel regions for dissimilar-year calculations; regression/filter
scratch and index tails are enlarged for short spatial windows. The natural
spline back-substitution starts at index 2, since its last endpoint is already
zero and the original index-3 iteration reads past `y2[4]`. Spline fitting needs
at least four known points. These repairs do not change valid source formulas.
Source artifacts such as the transposed slope lookup, sequential weight
normalization, dissimilar-year scratch offsets, zero-variance IEEE results,
unfiltered low-NDVI zero output, and checksum's `value < 1 || value > 0`
predicate are intentionally retained. No fast-math is used.

`make check` runs separate long-double mathematical oracles, deriving SG
weights from polynomial least squares and spline derivatives by dense
elimination. It checks conversion, quality flags, year selection, linear
interpolation/extrapolation, Pearson correlation, OLS regression, snow
replacement, natural splines, both weighted SG iterations and valley repair.
Tolerance is `1e-3 * max(1, abs(expected))`; it is never widened.

For a distinct exact-data smoke test, use
`python3 smoke_data.py /absolute/path/to/smoke-output`, then run
`./main /absolute/path/to/smoke-output/smoke.txt`. This extracts the same 8×8
crop from every exact raster, using all 18 years and original parameters.
It does not replace the standard workload.

Independent accuracy and ASan/UBSan passed; exact-data crop checksum
`10627.3 26496 0.40109`. After an initial 180-second validation timeout,
the original full workload completed all 20 chunks. Its final checksum is
`2.85539e+08 596160000 0.478964`. Independent accuracy was rerun successfully
with 2312 comparisons and maximum absolute error `8.30168e-7`.
CUDA execution comparison is unavailable: no nvcc, NVIDIA device nodes or
driver utility. There is no stsg OpenMP sibling. CUDA sources were read-only.
