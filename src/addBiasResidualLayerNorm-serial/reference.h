// Owned extraction of ../addBiasResidualLayerNorm-cuda/reference.h.
// Only OpenMP pragmas removed; the original grouping and FP32 arithmetic stay.
#pragma once
#include <cmath>

template <typename T>
void reference(T* out, const T* input, const T* bias, const T* gamma,
               const T* beta, float layernorm_eps, int num_rows, int n)
{
  for (int row = 0; row < num_rows; ++row) {
    const int base = row * n;
    float mean = 0.0f;
    for (int i = 0; i < n; ++i) {
      out[base + i] += input[base + i] + bias[i];
      mean += (float)out[base + i];
    }
    mean /= static_cast<float>(n);
    float variance = 0.0f;
    for (int i = 0; i < n; ++i) {
      float diff = (float)out[base + i] - mean;
      variance += diff * diff;
    }
    float inv_std = 1.0f / std::sqrt(variance / static_cast<float>(n) + layernorm_eps);
    for (int i = 0; i < n; ++i) {
      out[base + i] = ((float)out[base + i] - mean) * inv_std * (float)gamma[i] + (float)beta[i];
    }
  }
}
