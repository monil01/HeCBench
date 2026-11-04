# minimod serial acoustic-wave reference

`make run` retains the original warm-up, one measured iteration, grid256 and
1000 steps. `make smoke` separately uses grid56/four steps. Defaults and
--grid/--tsize/--nsteps/--niters/--warm-up/--finalio are retained. Fixed27-cell
absorbing regions require nonoverlapping physical grids of at least55 cells;
invalid CLI values are rejected instead of source invalid CUDA launches.

All seven source regions execute in the same order: front/top/left PML,
interior eighth-order stencil, right/bottom/back PML. Float operation order,
quadratic profiles, physical constants, Gaussian source, auxiliary phi update,
two-field recurrence, source injection, buffer swaps and final snapshot are
preserved. Host memory replaces device transfers, with scratch setup before
kernel timing and inside modeling timing. Real steady-clock kernel timings
cover every step; initialization, checksum and I/O are outside them.

Original source defect: the injection loop reads source[1] through source[steps]
although only source[0..steps-1] exists. This port retains the skipped source[0]
and every defined injection, and generates source[steps] using the same analytic
Gaussian waveform at t=dt*steps. This repairs the undefined final read without
shifting the injection schedule. No equivalence is asserted to its original
undefined value or the earlier serial zero extension.
Unused halo/padding values are zero initialized. Source profile offsets,
extra x-padding, z-alignment, lead padding and checksum bounds are retained.

`make check` uses a separately indexed direct-convolution double oracle,
independent closed-form quadratic profiles, source injections, odd/even buffer
swaps and complete1/2/5-step evolution on grids55/56/63. All3,552,228 compared
values pass the prescribed1e-3*max(1,abs(expected)) tolerance; maximum scaled
error3.01e-7. This is independent small-grid accuracy, not proof of a completed
full standard workload. Full-standard status is recorded in the local manifest.
CUDA execution is unavailable here; no accelerator match is claimed.
