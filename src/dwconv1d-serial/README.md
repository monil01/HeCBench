# Serial depthwise causal convolution

The original B32/C768/T768 pipeline runs two full warmups and one benchmark:
forward, FP32 strange loss, chain rule, input/kernel gradients and batch kernel
gradient reduction. All tensor arithmetic remains FP32. Explicit float FMA
models source contraction; other contraction is disabled. The kernel-gradient
common four-lane loop precedes source boundary tails, preserving sum order.

The separate source-body FP32 oracle matches every standard output/gradient
exactly. An independent double scatter/Jacobian oracle and explicit loss finite
differences also check mathematical correctness. Original torch.allclose
atol1e-8/rtol1e-5 is unchanged. Signed small cases expose original near-zero
FP32-vs-double/PyTorch CPU cancellation disagreements; they are diagnostic
limitations, not hidden by precision promotion or relaxed tolerances.

Host seed42 mt19937 and deterministic FP32 loss/batch trees replace backend RNG
and reduction choices; no bitwise GPU match is claimed. Host CMake, sanitizer,
full-size numerical-failure injection and independent checks pass.
