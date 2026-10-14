# Median filter serial CPU reference

`make` uses g++ and the read-only shared PPM utilities in ../boxfilter-sycl.
`make run` uses the authentic ../medianfilter-sycl/data/SierrasRGB.ppm and
**1000 cycles plus one untimed warmup**, exactly the original standard.
`make check` checks the whole image plus corners, partial16x4 tiles, all
256 gray levels and independent channel/alpha patterns. CMake builds the
same serial and accuracy sources.

MedianFilter.cpp restores every16x4 logical lane of the original OMP/CUDA
kernel. All18x6 shared-halo loads complete before any lane computes. Each
lane counts its nine RGB samples against the FP32 estimate eight times,
updates the original bounds and packs three bytes with zero alpha. No
bitfilter, sorting or cached-output substitute is used in production.
Timing covers these full loads and computations on every requested cycle,
not image I/O, setup, host helper or verification.

MedianFilterHost.cpp is the **unchanged actual original CPU helper**, with
its NVIDIA notice retained. The native comparison uses the original
shrCompareuit: float-cast packed uint values, strict diff <1, and strict
error_count < pixel_count*.0001. These details are not a bytewise ±1 test.
The original helper/kernel's binary search rounds an exact zero byte median
to1 (final estimate.5 plus.5); this source endpoint behavior is preserved,
not silently replaced by a mathematical median0.

P1 safety repairs: guard output y, not the shifted read y; compare only
actual pixels (the original smaller-image unused max buffer was undefined);
load into an initially null byte buffer and form input words explicitly
after loading; preflight dimensions/header/payload before the shared reader
can allocate or loop on malformed EOF. The source shrLoadPPM4ub actually
keeps any supplied nonnull output pointer rather than reallocating it.
Repeat/image failures and FAIL return nonzero. No tolerance widening.

The independent accuracy executable reads the authentic payload separately,
sorts each nine-byte neighborhood by insertion rank and applies the proven
source zero endpoint, compares every output word against both the kernel
and original helper, and checks sentinel/alpha/tail behavior. To additionally
run negative source-comparator boundary tests without default log files, set
MEDIANFILTER_TEST_LOG to a writable private log pathname.

Original NVIDIA notices remain; the inherited source refers to the NVIDIA
SDK EULA, not an invented replacement license. No GPU toolchain, authored
SIMD, threads, OpenMP/offload or new templates. Shared utility templates are
read-only inherited helpers. GPU unavailable: source audit only, no GPU
match claimed.
