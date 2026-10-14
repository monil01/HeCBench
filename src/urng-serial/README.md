# Serial URNG

`make run` performs all original 1000 pixel-noise sweeps on the authentic
128x128 BMP in `../urng-sycl/URNG_Input.bmp`. Build requires a host C++17 compiler
only. `make check` independently verifies modular RNG equations and every image
channel, saturation boundaries and logical tails. CMake builds both targets.

Every timed repetition recomputes all pixel RNG draws and FP32 channel outputs.
The original average-mean check and output labels remain unchanged. Input loading,
validation and final mean are outside timing; no outputs or RNG are cached.

Source OMP/CUDA shuffle addressing `NTAB*j+tid` overlaps different lanes, so a
concurrent execution has data races. This serial reference finishes each lane
before the next, using compact private storage for its identical shuffle cells.
All integer recurrence, including the final unused advancement, and all source
FP32 operations are retained. Exact original individual lane-body parity is
checked, not race-dependent GPU execution parity. No GPU execution is claimed.

Local scalar four-field structs replace source accelerator vector types; no
authored SIMD, OpenMP or threading. Undefined invalid CLI/BMP assumptions are
rejected before the shared read-only SDK loader. Valid uncompressed 8/24-bit
source BMP layouts with unpadded rows are retained, including palette conventions.
