// Scalar OMP kernel bodies; provenance and original license in README.md/LICENSE.
#include "kernel.h"
#include <chrono>

void channel_shuffle_nchw_kernel(int n_batches, int groups, int group_channels,
                                int spatial, const float* x, float* y) {
  const int channels = groups * group_channels;
  for (int n = 0; n < n_batches; n++) {
    for (int c = 0; c < channels; c++) {
      for (int s = 0; s < spatial; s++) {
        y[(n * channels + c) * spatial + s] =
            x[(n * channels + (c % groups) * group_channels + c / groups) * spatial + s];
      }
    }
  }
}

void channel_shuffle_nhwc_kernel(int outer, int groups, int group_channels,
                                const float* x, float* y) {
  const int channels = groups * group_channels;
  for (int o = 0; o < outer; o++) {
    for (int i = 0; i < channels; i++) {
      y[o * channels + i] =
          x[o * channels + (i % groups) * group_channels + i / groups];
    }
  }
}

bool channel_shuffle_nchw(float* x, int n, int c, int g, int numel,
                          float* y, long& time, int repeat) {
  if (g <= 0 || c % g != 0 || numel < n * c) return false;
  const int group_channels = c / g;
  const int spatial = numel / (n * c);
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    channel_shuffle_nchw_kernel(n, g, group_channels, spatial, x, y);
  }
  auto end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  return true;
}

bool channel_shuffle_nhwc(float* x, int n, int c, int g, int numel,
                          float* y, long& time, int repeat) {
  if (g <= 0 || c % g != 0 || numel < n * c) return false;
  const int group_channels = c / g;
  const int spatial = numel / (n * c);
  const int outer = n * spatial;
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    channel_shuffle_nhwc_kernel(outer, g, group_channels, x, y);
  }
  auto end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  return true;
}
