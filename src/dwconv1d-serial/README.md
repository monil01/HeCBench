# Serial depthwise causal convolution

The original B32/C768/T768 pipeline runs two full warmups and one benchmark:
forward, FP32 strange loss, chain rule, input/kernel gradients and batch kernel
gradient reduction. All tensor arithmetic remains FP32. Explicit float FMA
models source contraction; other contraction is disabled. The kernel-gradient
input-gradient dot product uses ascending filter order with separate FP32
products, matching the original run.py RUN_PYTORCH/autograd verifier. This
repairs signed near-zero cancellation from the CUDA four-lane/FMA order;
forward and weight-gradient contraction remain unchanged.

The separate FP32 source adapter applies the same input-gradient correction.
An independent double scatter/Jacobian oracle and explicit loss finite
differences also check mathematical correctness. Original torch.allclose
atol1e-8/rtol1e-5 is unchanged. Signed small cases expose original near-zero
FP32-vs-ideal-double cancellation disagreements also present in the original
FP32 PyTorch reference; these remain diagnostics. Original acceptance is
torch.allclose against FP32 PyTorch/autograd, not ideal-double derivatives.
No precision promotion or tolerance relaxation is used.

Host seed42 mt19937 and deterministic FP32 loss/batch trees replace backend RNG
and reduction choices; no bitwise GPU match is claimed. Host CMake, sanitizer,
full-size numerical-failure injection and independent checks pass.
