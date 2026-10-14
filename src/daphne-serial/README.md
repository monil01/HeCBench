Authentic Daphne/Autoware points2image in plain C++17. Make run executes the
original ./main -p 1 protocol over ALL cases in the input file; the published
canonical dataset contains five cases, 278105 measured points, and 800x600 images.
The prior 100000-point synthetic/fixed-calibration surrogate has been removed.

Place genuine p2i_input.dat and p2i_output.dat in data/, or set DATA_DIR for Make
or DAPHNE_DATA_DIR for direct/CMake execution. Original CLI accepts no args
(default -p1) or -p N to group independent testcases, not to reduce/repeat shapes.
Input/reference data are ignored build artifacts and must not be committed.

Historical HeCBench CUDA data/README directs the primary repository:
https://github.com/esa-tu-darmstadt/daphne-benchmark/tree/master/data
Its genuine p2i_input.dat.gz and p2i_output.dat.gz can be decompressed directly.
Gzip Git blob SHA1 respectively de70d9674dc81f246c31e592bed022a8d8c117d1 and
be0c2d92a6b40ba9336c2d248287914e4e33284b. Decompressed SHA256:

- input: 7f6e639c71ea32ef46058844598981c81b725111808a0d50170e154c5144839f
- reference: 274f2ebef3884a9dbd67940c91e89877e709c4323c53b0e756a8d9fcee85ed38

FP32 byte-strided pointcloud and FP64 calibration matrices/coefficients are read
unchanged. Geometry follows transpose rotation/negative transformed translation,
depth>2.5, perspective, radial/tangential distortion, intrinsics and int(u+.5)
truncation. FP32 image channels store nearest depth in centimeters, intensity,
minimum/maximum heights and used-row bounds. The primary CPU rule takes maximum
intensity when stored depths tie, replacing race-dependent GPU intensity writes.
Height channels follow historical CUDA/primary CPU constants (-1.25 and 0);
the primary OMP height2 variant differs outside the canonical height1 data.

Real steady-clock timing covers image allocation/initialization, matrix
preprocessing and complete projection/rasterization. Reading/reference checking
is outside timing, as in the source pause/unpause protocol. Original stdout
labels and absolute MAX_EPS=0.001 are preserved; dimensions/bounds must match.
Failures/nonfinite output now return nonzero, and malformed binary reads/CLI are
rejected safely. Invalid nonfinite/out-of-int-range projected points are skipped;
canonical measured data contains none of these exceptions.

Host g++ Make and standalone CMake only; no threads, source SIMD or offload APIs.
Original licensing retained in LICENSE.Apache/LICENSE.Autoware/LICENSE.BSD.
Independent long-double math, literal primary CPU function and genuine output
artifacts validate every channel; no runtime GPU numerical match is claimed.
