# Serial morphology

`make && make run` runs BOTH original workloads:

```
./main 32 32 8192 8192 100
./main 64 64 8192 8192 100
```

The original unsigned-char van Herk/Gil-Werman algorithm is retained. Every
horizontal/vertical tile loads both halves of its shared buffer, then initializes
all scan lanes. Each power-of-two scan round completes all forward/reverse
reads before any lane writes (the original barriers). All output lanes execute
the source bounds/border rules. Existing source templates remain; no new
template framework, SIMD intrinsics, threads, offload, generic min/max window
algorithm or cached/reduced repetitions are used in production.

The source image is initialized once with one white pixel at
`(height/2-1,width/2-1)`. Every repetition modifies that image in place: dilation,
then erosion. Temporary image zeroing remains before each timed operation;
the timer covers both horizontal and vertical passes, not initialization.
Original nanosecond accumulation and the `1e-9f` conversion remain unchanged.
Successful stdout retains the two timing lines and original `PASS`/`FAIL`.
FAIL now returns 1; the integer checksum uses uint64 to avoid failure-case
overflow, without changing the equality criterion.

Important source contracts (not conventional neutral-border morphology):

- Horizontal margins remain zero from temporary-image initialization.
- Vertical margins are WHITE for dilation, BLACK for erosion.
- Output centers satisfy `size/2 <= center < dimension-size/2`; for even sizes
  this excludes one additional otherwise-valid window on the right/bottom.
- The floor(size/2) anchor means interior even-kernel closing moves the impulse
  by (+1,+1) per repetition; the original100 runs end at (4195,4195).
- Only unloaded/inactive shared-buffer entries are defined as zero. Values
  contributing to any valid window retain the original source loads. The fixed
  256-byte OMP scratch imposes kernel sizes 1..64; both odd and even are valid
  despite stale original header comments claiming odd only.

CLI rejects nonpositive/noninteger/out-of-int-range arguments, kernels>64 and
image indexing beyond safe int bounds; allocation failures are diagnosed.
Source-generated input requires no external dataset. Private validation logs
live in `.porting-state/porting_logs/morphology-serial/`: full source CPU image
and horizontal intermediate comparisons plus independent deque/brute-force and
known-case mathematics. GPU unavailable: no GPU runtime match is claimed.
