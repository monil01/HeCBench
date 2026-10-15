#include "kernel.h"
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

void softmax_forward(int kernel_num, float* out, const float* inp, int N, int C,
                     int block_size) {
  if (!out || !inp || out == inp || N <= 0 || C <= 0 || block_size < 1 ||
      block_size > 1024 || (block_size & (block_size - 1)) ||
      (kernel_num != 1 && kernel_num != 2)) {
    std::fprintf(stderr, "Invalid softmax geometry or kernel\n");
    std::exit(EXIT_FAILURE);
  }
  for (int row = 0; row < N; ++row) {
    const float* x = inp + std::size_t(row) * C;
    float* y = out + std::size_t(row) * C;
    if (kernel_num == 1) {
      // Original OMP parallel-for reductions, not a flat whole-row sum.
      // Canonical static contiguous chunks: the first C%block_size workers
      // receive one extra item. FP32 worker partials publish before each tree.
      float partial[1024];
      const int width = C / block_size, extra = C % block_size;
      for (int tid = 0; tid < block_size; ++tid) {
        const int begin = tid * width + (tid < extra ? tid : extra);
        const int end = begin + width + (tid < extra);
        float maximum = -INFINITY;
        for (int i = begin; i < end; ++i) maximum = fmaxf(x[i], maximum);
        partial[tid] = maximum;
      }
      for (int stride = block_size / 2; stride > 0; stride /= 2)
        for (int tid = 0; tid < stride; ++tid)
          partial[tid] = fmaxf(partial[tid], partial[tid + stride]);
      const float maxval = partial[0];
      for (int tid = 0; tid < block_size; ++tid) {
        const int begin = tid * width + (tid < extra ? tid : extra);
        const int end = begin + width + (tid < extra);
        float sum = 0.0f;
        for (int i = begin; i < end; ++i) sum += expf(x[i] - maxval);
        partial[tid] = sum;
      }
      for (int stride = block_size / 2; stride > 0; stride /= 2)
        for (int tid = 0; tid < stride; ++tid)
          partial[tid] += partial[tid + stride];
      const float sumval = partial[0];
      for (int tid = 0; tid < block_size; ++tid) {
        const int begin = tid * width + (tid < extra ? tid : extra);
        const int end = begin + width + (tid < extra);
        for (int i = begin; i < end; ++i) y[i] = expf(x[i] - maxval) / sumval;
      }
    } else {
      float smem[1024], maxima[1024], sums[1024];
      // All lanes publish their private maximum/sum before any shared read.
      for (int tid = 0; tid < block_size; ++tid) {
        float maxval = -INFINITY, sumval = 0.0f;
        for (int i = tid; i < C; i += block_size) {
          float v = x[i];
          if (v > maxval) {
            sumval *= expf(maxval - v);
            maxval = v;
          }
          sumval += expf(v - maxval);
        }
        maxima[tid] = maxval;
        sums[tid] = sumval;
        smem[tid] = maxval;
      }
      for (int stride = block_size / 2; stride > 0; stride /= 2)
        for (int tid = 0; tid < stride; ++tid)
          smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
      const float global_maxval = smem[0];
      for (int tid = 0; tid < block_size; ++tid)
        smem[tid] = sums[tid] * expf(maxima[tid] - global_maxval);
      for (int stride = block_size / 2; stride > 0; stride /= 2)
        for (int tid = 0; tid < stride; ++tid)
          smem[tid] += smem[tid + stride];
      const float global_sum = smem[0];
      for (int tid = 0; tid < block_size; ++tid)
        for (int i = tid; i < C; i += block_size)
          y[i] = expf(x[i] - global_maxval) / global_sum;
    }
  }
}
