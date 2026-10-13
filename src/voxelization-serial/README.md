Plain serial CPU voxelization, derived from the CUDA driver and kernels.

`make run` preserves `./main data/test/ 100000`. Both original real point
clouds completed all 100000 voxelization and feature-extraction repetitions.
The unchanged datasets are accessed through the local `data` symlink and
are not committed. Counts and in-place feature means persist across repeats,
as in the source; repeats are not replaced with cached outputs.

The build/scatter stages run in increasing input point order. GPU atomics can
select a different valid order, particularly when more than ten points occupy
a voxel. Source ranges, binary32 expressions, capped storage, indices, and
binary16 nearest-even rounding are retained. Invalid records and nonfinite
coordinates are rejected rather than invoking undefined source conversions.
Only real voxels are extracted, excluding extra unguarded CUDA launch lanes.

`make check` uses an independent sorted-map grouping and arithmetic oracle,
both real clouds at one repeat, 19 small/random fixtures including persistent
repeats, and 355994 numerical binary16 conversion checks. Integer and half
outputs compare exactly. These accuracy cases are distinct from the original
full standard run. ASan/UBSan and CMake checks also passed.

CUDA execution comparison is unavailable because of the installed driver's
incompatibility; no GPU equality is claimed. Read-only source comparison and
full evidence are recorded in `.porting-state/porting_logs/voxelization-serial`.
Serial timings measure completed computation rather than asynchronous enqueue.
