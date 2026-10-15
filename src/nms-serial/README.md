# Plain serial NMS

`make && make run` preserves original OMP arguments:

```
./main ../nms-cuda/detections.txt output.txt 1000
```

The tracked original detections file contains2997 records. No random input or
external download is used. Coordinates/side are read as signed ints, converted
to float; scores are float. All4096 point slots are zero-initialized. Map extent
is the original count rounded to16 (3008 for standard data); mask storage/row
stride remains4096x4096. Unwritten mask cells remain1.

This source algorithm is NOT greedy IoU NMS. For every ordered pair with strictly
lower score, it computes inclusive intersection divided by the HIGHER box's
`(side+1)^2`, then writes `(ratio < 0.3f) && (higher_side != 0)`. Equal scores do
not suppress one another. A suppressed higher-scored box still suppresses lower
ones. Zero/negative dimensions retain the source FP behavior, including NaN
comparisons for side-1 and zero-side suppression even when boxes are disjoint.
Do not substitute union area, sorting, greedy selection, clipped geometry or a
different threshold comparison.

Reduction executes all actual teams,32 partitions x128 lanes per row, with
shared initialization before the first partition and complete AND before final
lane publications. No early exit on a zero mask. BYTE_ATOMIC=no (original OMP
default) uses unsigned shared state; `make -B BYTE_ATOMIC=yes` uses uchar state.
Both modes have the same exact0/1 result. No templates/SIMD intrinsics/threads/
offload or reference oracle are authored into production.

Every one of1000 map iterations and1000 reduction iterations executes the full
original algorithm; no cached masks or repeated-output substitution. Timers
retain the original signed nanosecond count times float1e-9f, then float repeat
division (printf promotes that float result), excluding
input/output/setup. Output detections retain input order and `%d,%d,%d,%f` format.
Native has no PASS label or accuracy self-check; it prints the real survivor
count. Independent validation evidence lives in the matching private port logs.

Invalid/empty/over4096/oversized/malformed data, nonfinite scores, unsafe integer
conversions, nonpositive/invalid repeat, allocation and output errors are guarded.
Valid standard parsing matches original fscanf point bits exactly. No precision
or tolerance changes. Read-only OMP/CUDA source + CPU comparisons are not a GPU
execution/match claim; GPU is unavailable.
