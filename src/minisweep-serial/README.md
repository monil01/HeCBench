# Plain serial MiniSweep

The parent translation unit includes `utils.cpp` and `kernels.cpp`; compile
`main.cpp` only. The original two `make run` workloads are retained: 100 sweeps
of the default 5×5×5 problem, then one 32×32×64 sweep with 64 energy groups and
32 angles. Default moment/unknown counts are both four. The source fixes one
z block internally; its `--nblock_z 64` command hint is still ignored as before.

All eight octants, wavefront dependencies, moment/angle transforms, normalized
face fluxes and iteration pointer swaps remain source double-precision loops.
The dense transforms' second differences annihilate affine fields, producing
the original manufactured fixed point. Independent checks cover every actual
final state field, transform identities, nonmanufactured transport cells, all
three face writes, odd grids and angle/energy boundaries. No cached identity
substitution, generic solver, SIMD, threads or offload is used.

The local parser rejects missing/malformed/out-of-range integer operands.
Checked allocations and integer-index/helper-polynomial bounds reject source
undefined overflow domains. Valid standard sizes, iterations, initial state,
comparison (`normsqdiff == 0`) and computation/timing regions are unchanged.
The source still reports verification through its original output/status rule.

`MINISWEEP_SERIAL_DUMP=/absolute/prefix` optionally writes the two final FP64
state buffers after timing, with dimensions appended to the filename. Kernel
throughput is labeled serial. Source OMP execution was compared on an ordinary
host compiler without OpenMP; no executed GPU match is claimed.
