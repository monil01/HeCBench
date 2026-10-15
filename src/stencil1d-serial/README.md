# Stencil1D serial reference

`make run` restores original `134217728 1000`, not the former `1024 2`.
The unchanged 256-lane tile publication and radius-7, 15-add integer stencil
are in a separate production translation unit. All 1,000 physical calls are
retained without LTO or cached/prefix-formula production shortcuts:
134,217,728,000 point outputs and 2,013,265,920,000 integer additions.

The original input is `a[i]=i`, including seven real right-padding elements.
Only the seven out-of-domain left neighbors are zero: there is no zero-right
boundary. Every tile publishes all 270 shared/halo entries before the separate
output loop consumes them. The original all-output CPU verification, including
its first-14 ramp-specific formula and exact diagnostics, remains after timing.
This first-14 verifier is specific to the generated ramp, not a generic checker
for arbitrary API input. Native FAIL now returns nonzero as before this repair.

Strict positive decimal arguments, a multiple-of-256 length and
`length <= INT_MAX/15` keep original ramp sums and padding/index arithmetic
defined. The original 134,217,728-point workload is inside this domain; larger
overflowing source domains are rejected, not silently reduced. Allocation and
evidence errors return nonzero. Integer representation is checked as int32.
No production numerical precision or tolerance is changed; exact equality is
required. There are no authored templates, SIMD intrinsics or threads.

`accuracy --fixtures` checks source/direct sums and independent int64 prefix
intervals, constant/ramp/alternating/impulse/irregular/extreme safe-int patterns,
repeat reset, every tile/halo bound, canaries and input immutability.
`accuracy --state file` checks every actual input and output using independent
prefix integrals and the ramp's arithmetic-progression closed form, alongside
literal scalar source CPU sums. These test-only wide computations are not
substituted into the timed kernel.

`STENCIL1D_STATE_FILE=path` writes a new final input/output capture, or fully
byte-compares both newly computed arrays to an existing capture without ever
feeding it into production. The standard frame is 1,073,741,900 bytes including
the 48-byte geometry/repeat header. CMake executes the full 1,000 calls then
compares every final byte to the Make capture, so it needs no duplicate file.
Only final arrays are captured, not all overwritten intermediate repetitions.
Evidence I/O is after computation, timing and the original CPU check. The
sanitizer artifact checker is not a claim of full 1,000-call sanitized native
execution. Private checkpoints record actual full native and validation exits;
bounded PASS alone is not full-standard coverage.

Original OMP/CUDA tile semantics were audited read-only. No accelerator was
executed, and CPU timings do not establish GPU performance or runtime parity.
Original attribution is retained; no new license grant is asserted.
