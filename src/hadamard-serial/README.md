# Serial typed Walsh-Hadamard reference

`make run` executes BOTH original1024/32768-batch cases,100 repeats, all five
dimensions8/64/512/4096/32768, and float/Half/BFloat16 in original order.
Every case has30 complete warmups. Half/BFloat16 use real uint16 input/output
storage, FP32 butterflies, source FP32 scale and rounded output stores.
Seed19937, every random draw, every repeated transform and source timing/stdout
shape are retained; no cached output or authored SIMD/threading is used.

All30 standard cases passed, checking3796328448 outputs against source FP32
and independent mathematical references at the original absolute1e-3 tolerance.
Descending double contractions independently check every raw standard result;
maximum absolute error1.82891e-5. Actual original CPU header checks337032
additional outputs exactly, including all five source scale values.
`make check` tests331072 IEEE primitive cases and3504 exact constant/impulse
outputs plus nine small cases; CMake and ASan/UBSan pass.

Changing to double accumulation before final dtype rounding crosses3208
quantization boundaries by more than1e-3. These diagnostic differences are
reported honestly; production remains source FP32, not promoted to make an
ideal-double comparison pass. NaN classification is tested, not universal CUDA
payload identity. No GPU execution or bitwise GPU-match claim is made.
