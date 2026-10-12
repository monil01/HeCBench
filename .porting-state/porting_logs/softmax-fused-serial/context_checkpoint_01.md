# softmax-fused serial checkpoint

Status: verified
Agent: codex

Implemented `src/softmax-fused-serial` as a host-only C++ reference. It preserves
the five-argument benchmark interface, scaled masked row-wise softmax, and both
mask layouts used by the CUDA/SYCL source. Bounded verification covered both
layouts with `2 2 8 16 2` and emitted `PASS`.

Source reference: `src/softmax-fused-cuda/main.cu` and `reference.h`.
