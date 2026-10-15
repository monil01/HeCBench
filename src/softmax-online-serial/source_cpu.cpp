// Correctness-only CPU interpretation of original softmax-online-omp/main.cpp.
// Original lane bodies retained, with barriers split into whole-lane phases.
// This is NOT a GPU measurement or a specified OpenMP FP reduction order.
#include "source_cpu.h"
#include <cmath>
#include <cstddef>

void source_softmax(int kind, float* out, const float* in, int rows, int cols,
                    int block) {
  struct Lane { float maxval, sumval; } lane[1024];
  float smem[1024];
  for (int row = 0; row < rows; ++row) {
    const float* x = in + std::size_t(row) * cols;
    float* y = out + std::size_t(row) * cols;
    if (kind == 1) {
      // Independently lay out source OMP static chunks with a running cursor.
      // Reduction barriers become complete worker publication/tree stages.
      int cursor = 0;
      for (int worker = 0; worker < block; ++worker) {
        const int length = cols / block + (worker < cols % block);
        lane[worker].maxval = -INFINITY;
        for (int i = cursor; i < cursor + length; ++i)
          lane[worker].maxval = fmaxf(x[i], lane[worker].maxval);
        smem[worker] = lane[worker].maxval;
        cursor += length;
      }
      for (int level = block; level > 1; level /= 2)
        for (int worker = 0; worker < level / 2; ++worker)
          smem[worker] = fmaxf(smem[worker], smem[worker + level / 2]);
      const float maximum = smem[0];
      cursor = 0;
      for (int worker = 0; worker < block; ++worker) {
        const int length = cols / block + (worker < cols % block);
        lane[worker].sumval = 0.0f;
        for (int i = cursor; i < cursor + length; ++i)
          lane[worker].sumval += expf(x[i] - maximum);
        smem[worker] = lane[worker].sumval;
        cursor += length;
      }
      for (int level = block; level > 1; level /= 2)
        for (int worker = 0; worker < level / 2; ++worker)
          smem[worker] += smem[worker + level / 2];
      const float denominator = smem[0];
      cursor = 0;
      for (int worker = 0; worker < block; ++worker) {
        const int length = cols / block + (worker < cols % block);
        for (int i = cursor; i < cursor + length; ++i)
          y[i] = expf(x[i] - maximum) / denominator;
        cursor += length;
      }
      continue;
    }
    for (int tid = 0; tid < block; ++tid) {
      float maxval = -INFINITY, sumval = 0.0f;
      for (int i = tid; i < cols; i += block) {
        float v = x[i];
        if (v > maxval) {
          sumval *= expf(maxval - v);
          maxval = v;
        }
        sumval += expf(v - maxval);
      }
      lane[tid].maxval = maxval;
      lane[tid].sumval = sumval;
      smem[tid] = maxval;
    }
    for (int stride = block / 2; stride > 0; stride /= 2)
      for (int tid = 0; tid < block; ++tid)
        if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
    float global_maxval = smem[0];
    for (int tid = 0; tid < block; ++tid)
      smem[tid] = lane[tid].sumval * expf(lane[tid].maxval - global_maxval);
    for (int stride = block / 2; stride > 0; stride /= 2)
      for (int tid = 0; tid < block; ++tid)
        if (tid < stride) smem[tid] += smem[tid + stride];
    float global_sum = smem[0];
    for (int tid = 0; tid < block; ++tid)
      for (int i = tid; i < cols; i += block)
        y[i] = expf(x[i] - global_maxval) / global_sum;
  }
}
