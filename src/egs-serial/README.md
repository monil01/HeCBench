Plain serial CPU EGS photon transport, derived from the adjacent CUDA source.

`make data` retrieves the original DVC archive and verifies its MD5 before
extracting it. `make run` retains the original no-argument workload: 100 million
histories, seed 1325631759, 32³ phantom, 512² detector, 80 blocks of 16 groups of
32 particle lanes, and 32768 outer iterations per batch. Groups are processed
sequentially using scalar C++; they preserve the source's random consumption
and rejection synchronization. Histories can overshoot the target by a batch,
as in the source. This workload can take several minutes per batch on a CPU.

`make smoke` is a distinct small workload using the same real data (10000 target
histories, 16 iterations per batch). `make check` runs independent bit-polynomial
MTGP, geometry, input-probability, physics quadrature/conservation, and scoring
oracles. The default numerical tolerance is 1e-3*max(1,abs(expected)); the source's
20-ULP pixel-boundary rule is retained. Timing keeps simulation and detector
reduction separate from setup, copies and file output.

The source spectrum initializer has undefined out-of-bounds accesses: 145 bins
were treated as 146 bins. This port uses the intended 145 bins and 146 endpoints,
retaining all provided spectrum values. Initial particle storage is initialized;
empty detector images safely map to black. Invalid/truncated RNG input and
out-of-range cross-section tables fail rather than consume undefined data.
CPU libm and deterministic block/group/lane score ordering may differ from
device math and unspecified atomic ordering. Exact CUDA parity is not asserted.

Outputs preserve all count/energy p,c,r,m,t binary and bitmap files, including
the uint2 dimensions followed by float pixels, category labels, counters,
divergence statistics and timing statistics. After an initial240-second timeout,
the coordinator completed the original100-million-history workload in350.144s.
Source batch overshoot produced111747294 started andterminal histories; all
786484 independent full-output category/layout/finite/energy/accounting checks
passed. Independent402113 source/math checks also pass at unchanged tolerance.
GPU execution comparison remains unavailable. Detailed evidence is recorded
under .porting-state/porting_logs/egs-serial.
