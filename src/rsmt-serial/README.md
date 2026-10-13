Plain C++17 serial reference for the CUDA SFP rectilinear Steiner-tree heuristic.
The CUDA source and utils.h are the authoritative references. Coordinates and
per-net lengths are signed int, point/edge IDs are short, and totals are long.

Build with `make`; run with `make run`. The original argument is retained:
`./main newblue7.kraftwerk70.3d.80.20.82.m8.gr`.
The file is intentionally ignored by Git. Fetch its exact raw DVC object:

```
curl -fL https://hecbench-geekdude.s3.amazonaws.com/files/md5/8b/70aae8ccc5aa050941b5afb6854b40 -o newblue7.kraftwerk70.3d.80.20.82.m8.gr
md5sum newblue7.kraftwerk70.3d.80.20.82.m8.gr
```

Expected MD5: `8b70aae8ccc5aa050941b5afb6854b40`; size: 194316711 bytes.
The URL is derived from the repository's `.dvc/config` S3 remote and the CUDA
directory's checked-in DVC pointer. This is a raw file, so extraction is not
needed. The original public source is http://www.ispd.cc/contests/08/ispd08rc.html.

`make smoke` uses the separately named three-net `smoke.gr` fixture (wirelength
90, pins 9). `make accuracy` runs 548 deterministic algorithm tests.
`./accuracy newblue7.kraftwerk70.3d.80.20.82.m8.gr` additionally checks topology
for every standard net, and compares the exact points, edges and lengths to an
independent cut-enumeration Prim/edge-pair Steiner oracle for every standard net.
All integer comparisons require exact equality; no floating tolerance is used.

The source's pin truncation to 256, upper-edge coordinate clamping (including
below-lower-bound coordinates), Manhattan distances, strict distance updates,
active-slot Prim tie breaking and swap-removal, edge-index candidate tie breaks,
mutual selection, ascending ballot insertion order and repeated MST rebuilding
are retained. The first pass handles nets up to 32 pins; the worklist handles
larger nets. Two- and three-pin special cases remain unchanged. Zero-length
edges do not enter Steiner adjacency lists. Trailing capacity adjustments are
ignored, as in the source.

The serial representation stores active coordinates in a vector rather than
materializing unused -1 coordinate slots; it retains 2*n zero-initialized edge
slots, including the original treeLength padded-edge traversal. Adjacency uses
dynamic vectors instead of the GPU's eight-entry arrays. Atomics become ordered
integer min/max operations; scheduling among independent nets cannot affect
results. Malformed or truncated metadata is rejected safely instead of exposing
the source helper's uninitialized entries, one-past-end width parse, or EOF loop.

Timing includes result initialization, pin copying, both processing passes and
MST/Steiner work, excluding input parsing, storage allocation and result reduction.
The GPU launch-description line is replaced by a serial CPU description. The
original stdout had no PASS/FAIL selfcheck; PASS/FAIL is reserved for accuracy.
CUDA execution comparison requires nvcc and a CUDA device; it was unavailable
on the porting host. See manifest.json and the benchmark-specific checkpoint.
