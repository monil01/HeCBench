#include <math.h>
#include "kernel.h"
// Serial extraction: original OMP numerical helper bodies, separate TU to retain
// every physical per-lane reduction evaluation (no pure annotations or LTO).
// Copyright (c) 2021 Jisang Yoon
// All rights reserved.
//
// This source code is licensed under the Apache 2.0 license found in the
// LICENSE file in the root directory of this source tree.
//
float ReduceSum(const float* vec, const int length) {
  float s = 0.f;
  // #pragma omp parallel for reduction (+:s)
  for (int i = 0; i < length; i++) 
    s += vec[i];
  return s;
}

// reference: http://web.science.mq.edu.au/~mjohnson/code/digamma.c
float Digamma(float x) {
  float result = 0.0f, xx, xx2, xx4;
  for ( ; x < 7.0f; ++x)
    result -= 1.0f / x;
  x -= 0.5f;
  xx = 1.0f / x;
  xx2 = xx * xx;
  xx4 = xx2 * xx2;
  result += logf(x) + 1.0f / 24.0f * xx2 
    - 7.0f / 960.0f * xx4 + 31.0f / 8064.0f * xx4 * xx2 
    - 127.0f / 30720.0f * xx4 * xx4;
  return result;
}
