# SW4CK serial

Build with `make`; run the original workload with `make run`, equivalent to
`./main ../sw4ck-cuda/sw4ck.in 100`. CMake builds the same two translation
units: main.cpp includes utils.cpp, and curvilinear4sg.cpp includes all five
kernel fragments. Only a standard C++17 host compiler is required.

The authentic tracked input describes two grids, 378x378x20 and 749x749x24.
All fields, FP64 (`float_sw4` is double), initialization, coefficient/stretch
values, five kernel formulas/ranges, operation modes, 100 repetitions, timing
boundaries, expected norms, and output labels are retained. Each repetition
copies the immutable initial acceleration before timing, as the original
host-to-device update did. No work is skipped. No threads, offload, authored
SIMD, new templates, or alternative numerical solver are used. The inherited
Range template only computes logical extents.

Source quirks intentionally retained:

* Sarray initialization is interleaved, but kernel component indexing is planar.
* Coefficients and stretches are index/1000, not physical SBP coefficients.
  Physical conservation cannot be presumed at these synthetic boundaries.
* OpenMP top-boundary coefficient offsets differ from CUDA main's no_gp
  offsets. This port follows OpenMP. Its squared norms are
  2.25029616497965268 and 202.14311194058336696, yielding the native printed
  errors approximately 0.00323931% and 0.0454524%. A CPU audit of CUDA's pointer
  choice reproduces the unchanged native constants exactly. This is a source
  discrepancy, not a precision workaround. CUDA GPU execution was unavailable.
* Native verification prints percentage errors, but has no numerical tolerance,
  PASS/FAIL marker, or numerical-error exit code. Those semantics are unchanged.
* Original OpenMP kernel2 has no target pragma; the audit compares the complete
  intended five-stage CPU operator with explicit original device-reset semantics,
  not potentially broken OpenMP device placement or pragma-ignored accumulation.

Malformed inputs now fail cleanly: exactly two complete 15-field datasets,
known unique field names, consistent dimensions/strides/component counts,
original -2 halo conventions, representable indices, and a positive integer
repeat are required. Unused input metadata is retained, not reinterpreted.

Private audit evidence and long-run status are recorded in
`.porting-state/porting_logs/sw4ck-serial/`. Full-field source comparisons and
an independent long-double tensor/difference-stencil oracle are separate from
production code. Read the manifest/checkpoint for completed versus pending runs;
this document does not imply that an active full sanitizer run has passed.
