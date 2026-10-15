# DDBP plain CPU serial reference

Rodrigo de Barros Vimieiro's branchless distance-driven CT backprojection,
GPLv3-or-later notice retained in main.cpp. Not dynamic programming or quantum
chemistry. Build make; exact original standard make run invokes ./main NOARGS.
CMake also builds main and test-only accuracy/state-check executables.

Default volume1996x2457x78, detector1664x2048,15projections, all78slices and
all15angles. FP64 throughout; geometrydx=dy=.112,dz=1,du=dv=.14,DSD700,DDR0,
DAG25. srand123; ALL382525416volume RNGdraws consumed BEFORE51118080projection
draws, even though backprojection subsequently zeros the volume. No repeats/
warmups exist to shorten, no external input/DVC needed. No genericCT replacement.

Original pipeline: projection padding/copy; full detector/object boundaries;
zero volume; both source integration launch sequences; rotate tube/detector;
full detector-to-slice mappings; bilinear integral-image sampling; original
four-corner differentiation and angle weights, accumulate15views; normalize
by projections; original sequential checksum. All helper arithmetic unchanged.
Each integration team/lane executes original indices/in-place stride loop;
plain arrays/loops, no templates/SIMD/threads/offload/newprecision/cache.

IMPORTANT SOURCE LIMITATION: neither original OMP nor CUDA scan has barriers.
Define ascending team then ascending lane execution of each original in-place
stride loop; no unique parallel result or GPU-match claim. Source4-wide windows
at offsets k*9 leave gaps; retain them, not silently replace with ideal/global
prefix sums. A four-element all-ones window becomes1,2,4,7, not1,2,3,4.
This port references that specified source operator, NOT a certified physically
accurate ideal CT reconstruction. Independent tests expose this limitation.

Original padding zeros nPixY values, not nDetY. With native geometry it zeros
whole firstrow and temporarily partofnextrow restored by source memcpy. Retained;
internalAPI requires nPixY>=nDetY and zeroing within allocation to avoid undefined
unsupported geometries. Original valid work/arithmetic preserved. Guards reject
bad geometry/nonfinite output, check allocations; missing slice-bufferfree fixed.
ExtraCLIargs reject (standard has none). No native numericPASS/tolerance exists:
output is Total kernel execution and checksum, unchanged valid labels/order.

Optional DDBP_STATE_DUMP writes AFTER the original timer, before deallocation:
7uint64 dims(nx,ny,nz,detX,detY,nProj,idXProj+1),8geometrydoubles then all final
fieldbuffers: volume,rawprojections,integratedprojections,interpolatedslice,
detectorX/Y/Z,objectX/Y/Z,mappedX/Y,rotatedY/Z,tubeangles,detectorangles.
Each finalbuffer is complete, not every overwritten intermediate snapshot.
Default state493153955fielddoubles/3945231760bytes. No defaultdumpfile.

Test-only math_oracle models the actual source policy via an explicit integer
4x4linearoperator, long-double ray geometry/weighted projection sums/bilinear
weights, independent rectangle flux and sqrt angle identity; doublefullvolume
accumulation. Never linked in benchmark main. Knownmatrix/affine/flux/zero and
fullboundedall/selectedprojection fixtures; separatelyserialized original CPU
compares every actualbuffer byte. Independentmath fixedrunbook bound
1e-3*max(1,abs(expected)) declared beforetests, no native tolerance widened.
check_state actual.state checks full genuine RNGoffset and all fullvolume math.
Fullnative remains original noargs dimensions; fixtures are not standard runs.
