Plain serial reference for sc-cuda stable integer stream compaction.

Build with `make`; `make run` preserves standard `-a 0.1`, N=8388608,
50% retention, 5 warmups and 100 repetitions. `make smoke` is separate.
All original options are accepted. `DP=yes` permits dynamic-partition alpha
values; worker counts and alpha no longer distribute work across processors.
Tiles contain `REGISTERS` (default 32) times `-i` integers. Every tile is loaded
before its retained values are written at the accumulated prefix offset.

Input generation preserves srand(123), rand(), source float position selection,
zero sentinel and index+2 retained values. No external dataset is used by sc.
Output is the stable compacted prefix; the remaining array tail is unspecified.
An independent out-of-place copy_if oracle validates count and every retained
integer exactly, and also checks the original normalized L1 threshold <1e-6.
Mismatch prints `Test failed` and returns nonzero (source returned zero).

Timing follows the actual CUDA host timer: resets and all warmups/repetitions
are timed together, despite its help describing warmups as untimed. Allocation,
initialization and verification are outside the measured interval. GPU transfer,
launch, flags and synchronization overhead disappears in the serial execution.

CLI parsing rejects malformed/overflowing values and invalid percentages rather
than allowing undefined behavior or initialization hangs. N=0 is safely supported.
The count multiplication uses 64-bit arithmetic to avoid source signed overflow
for large inputs. The default input and computation are unchanged.
