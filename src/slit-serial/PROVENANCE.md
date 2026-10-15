# Slit serial reference

Driver and literal owned `reference.h` originate in `../slit-cuda/main.cu`
and `../slit-cuda/reference.h`, authored by Binu Amaratunga for the Seminar
in Parallelisation of Physics Calculations on GPUs with CUDA, Department
of Physics, Technical University of Munich. Their author notice is retained.
No separate license file was supplied in that directory; no license is invented here.

The pre-existing plain FP64 radix-2 core is retained, now in a separate TU.
It provides a canonical unscaled forward complex CPU FFT order for the opaque
CUFFT_Z2Z API, not cuFFT-internal operation order or performance equivalence.
The standard remains `./main 1024 1000`, with 54 real unit samples and no RNG.
Each repeat resets the separate in-place work buffer outside the FFT clock;
scratch/plan-equivalent setup and final host copy are also outside the clock.

The authentic CPU helper's arithmetic and traversal are unchanged. Additions are
allocation/error cleanup guards and optional observation calls before its final
scratch arrays are freed. It intentionally ignores imaginary
input in each one-dimensional pass and repeats one transpose assignment.
Thus it is not a correct general-complex/asymmetric reference. It is a distinct
native check for the source's centered symmetric real slit; independent complex
DFT fixtures check production without inheriting that limitation.

The existing explicit positive power-of-two domain guard is retained. cuFFT
supports additional sizes, but the supplied native CPU reference assumes radix2.
No new arbitrary-size algorithm or unsupported-domain extension is claimed.
Positive repeat and safe integer dimensions are required. Native absolute1e-3
is unchanged; nonfinite values now fail and FAIL returns nonzero.

Optional SLIT_CAPTURE_DIR exclusively writes actual final buffers; SLIT_COMPARE_DIR
compares every actual byte to retained fields before recording aliases. Both are
outside timing and never feed production. They are mutually exclusive. Captures
are final-call arrays only, not a history of 1000 intermediates. No GPU execution
or matching GPU arithmetic is claimed on this host.
