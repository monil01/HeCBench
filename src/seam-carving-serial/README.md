Plain serial C++ seam carving, derived from ../seam-carving-cuda.
The bundled decoder's optional SIMD paths are disabled with STBI_NO_SIMD.

`make run` preserves the original `Broadway_tower.jpg 100 -u` command.
The canonical JPEG is 411 x 279, RGB, and produces a 311 x 279 BMP.
No repeats or seed exist in the original; each requested seam is computed
and removed once. All three modes are supported: no flag, `-u`, and `-a`.
Initial update costs are computed before timing; all per-seam computation,
removal, and update operations are timed. Decode, allocation, flattening,
verification, and BMP writing are outside the timed region.

The input and bundled unmodified STB v2.19/v1.09 headers come from
`../seam-carving-cuda/image.tar.gz.dvc`: MD5
`02f1d1d3e6b5abad1b05b69ca0f04db4`, size 115725 bytes. `make run`
downloads and checks this exact public archive if the JPEG is missing.
Image SHA256: `4f56cfbd3c37decb8399e88a41a9813516bab19cc2951a1afea5b1c29c96cbde`.
The CUDA working directory currently has a different, 128 x 128 BMP under
the same JPEG filename; that file and its output are not canonical evidence.

Costs are signed 16-bit integers; cumulative values and maps use int.
RGB output is exact bytes. Integer accuracy checks require exact equality;
no floating tolerance is used or widened (default would be
`1e-3 * max(1, abs(expected))`). `make check` creates the update-mode BMP
with `make run`, then checks small distinct fixtures and the entire canonical
100-seam trajectory in all three modes. Its independent oracle uses
Dijkstra's algorithm, direct RGB formulas, and greedy path enumeration,
rather than a second invocation of the row dynamic program/pointer jumping.

Traceback minimizes previous-row M plus the destination's incoming edge cost,
matching the weighted dynamic program; strict comparisons prefer center then
left then right. Approximate edge ties prefer left then center then right. Approximate pointer
jumping follows the original launch hierarchy, which omits the final tail
of some non-power-of-two heights (canonical 279: sums the first 256 edges
of the 278-edge greedy path, while removing the full 279-row seam).

Defined boundary corrections: CUDA traceback tests `mid != current_w` and
can read beyond the active right edge. This port checks `mid+1 < current_w`.
The approximation kernel reads an uninitialized final-row map after the
last seam entry, and height-one input has no initialized reduction costs;
the port uses a final self-link and zero cost. Original approximate halo
threads also compute unused costs from uninitialized outer-halo pixels;
only the defined, consumed interior costs are reproduced. Undefined GPU
behavior is not claimed equivalent. Kernel tiling and parallel reduction
are replaced with deterministic scalar loops implementing their defined math.

The primary approximate map predicate includes cache row zero, which fills
rows at tile boundaries. Its original launch count misses only the final
transition row when height is 1 modulo 7 (for example 8 or 15), rather than
every seventh row. This scalar setup covers every transition row. A corrected
private primary model uses ceil(height/7) tiles, skips unused outer-halo cost
computations and the final unused map read, and defines height-one zero-edge
scores. All defined greedy edges and the finite pointer hierarchy remain.

No OpenMP sibling, nvcc, nvidia-smi, or live GPU is available in this
environment. CUDA sources are read-only semantic references; no GPU clean
or execution has been performed. Detailed evidence and checkpoints are in
`.porting-state/porting_logs/seam-carving-serial/` at repository root.
