# Separable convolution scalar reference

`make run` preserves `./main 8192 8192 1000`: one complete warmup followed by
all1,000 physical row-and-column recomputations. The seed2009,17coefficients,
FP32 arithmetic/kernel reversal/zero halo and original host comparison
(`Relative L2 norm`, threshold1e-6, PASS/FAIL and return0 convention) remain.

Each original row64-lane and column128-lane team completes all main/halo tile
loads before any lane computes. Preserve eight result steps, tile layouts,
column +1 padding and source tap order. No OMP/runtime stub, direct-convolution
replacement, cached repeats, authored SIMD/threads, new template framework or
higher-precision production. The original negative base pointers are replaced
by valid guarded integer-index addresses; no out-of-object pointer is formed.

Widths must be positive multiples128, heights positive multiples64 (the common
original assertion domain), repeat positive, signed index products representable.
Invalid integers, allocation and diagnostic I/O failures return1. Original
source copyright notices remain. `make check` independently checks full tile
coverage, pitched padding, asymmetric impulse/kernel direction, constant/identity
closed forms and direct long-double2D mathematics. No executed-GPU equality or
accelerator performance is claimed.

`CONVOLUTION_SERIAL_DUMP=/absolute/prefix` writes kernel, input, actual tile row
and column output plus the original host gold arrays as `.kernel.bin`,
`.input.bin`,`.row.bin`,`.out.bin`,`.gold.bin` after timing. In particular the
actual tile row is saved before the source host reference overwrites its buffer.
All are raw FP32; dimensions and repetitions are supplied by the command line.
