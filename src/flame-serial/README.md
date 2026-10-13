Plain serial CPU translation of the CUDA flame benchmark (GPL-3.0-or-later;
see COPYING). Build with `make`, run the original workload with `make run`
(`./main 1000`), or request the original vertex output using `make DUMP=yes`
after `make clean`. Initialization and dump printing are outside the timer.

All fixed dimensions, seed 2, MT warmup, signed permutation sort keys,
function mapping in groups of 32, 15 convergence steps, 64 generated points
per lane, and frame permutation advancement are preserved. Each permutation
is bijective, so convergence updates to permuted slots are independent.
Generation reads converged points without updating them.

The CUDA source uses numeric conversions from float to half to short, and
from short to half to float. The short arrays are not binary16 bit storage.
precision.hpp implements nearest-even binary16 rounding followed by integer
truncation, including CUDA saturation and NaN behavior. See NVIDIA's __half
and half conversion documentation:
https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/struct____half.html
https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html

Independent validation (outside the benchmark's timed program):
`g++ -std=c++17 -O2 -ffp-contract=off accuracy.cpp utils.cpp -o accuracy`
and `./accuracy`. Expected values use separate long-double formulas for
the configured variations (13, 5+7, 9), compiler scalar binary16 conversion,
independent function assignment, and a full-size mathematical pipeline fixture.
The default tolerance is 1e-3*max(1,abs(expected)); half rounding and stored
integer states require exact equality. Fixtures are distinct from standard data.

Upstream unimplemented variation cases are retained and never selected by
the benchmark's fixed configuration. They cause original compiler warnings
about uninitialized values; this port does not invent missing algorithms.

The exact DVC gold archive was retrieved and its MD5 verified. Its 2021
source (commit c839aed1a) ran 100 frames; the repeat argument was introduced
in 2022 (commit 89a83f449). At that historical repeat count, all 1048576
vertices (3145728 printed components) match archived gold exactly. The
current 1000-frame standard run is validated separately; comparing it with
the 100-frame artifact would compare different workloads.

Live comparison limitation: the existing CUDA binary cannot execute here
because the CUDA driver is insufficient; no flame OpenMP source is present.
Full logs, manifest, and checkpoint are in
.porting-state/porting_logs/flame-serial/.
