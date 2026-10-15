// Literal serialized OMP bodies; block_size is a scheduling label only.
#include "kernel.h"
#include <cmath>

void rmsnorm_forward_kernel (const float* inp, const float* gamma, float* out, 
                             int64_t N, int64_t H, float eps, int /*block_size*/)
{
  for (int64_t t = 0; t < N; t++) {
    const float* x = inp + t * H;
    
    // RMS
    float m = 0.0f;
    for (int i = 0; i < H; i++) {
      m += x[i] * x[i];
    }
    m = m/H;
    float s = 1.0f / sqrtf(m + eps);
    
    float* out_t = out + t * H;
    for (int64_t i = 0; i < H; i++) {
      float o = x[i] * s * gamma[i];
      out_t[i] = o;
    }
  }
}

void rmsnorm_forward_kernel2 (const float* inp, const float* gamma, float* out, 
                              int64_t N, int64_t H, float eps, int /*block_size*/)
{
  for (int64_t t = 0; t < N; t++) {
    // RMS
    float m = 0.0f;
    for (int i = 0; i < H; i++) {
      m += inp[t * H + i] * inp[t * H + i];
    }

    float s = 1.0f / sqrtf(m / H + eps);
    
    for (int64_t i = 0; i < H; i++) {
      out[t * H + i] = inp[t * H + i] * s * gamma[i];
    }
  }
}

