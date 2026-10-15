#include "kernel.h"
// Separate translation unit without LTO: every timed call scans the input.
double norm2_sum(const float *a, int n) {
  double sum = 0.0;
  for (int i = 0; i < n; i++) {
    float t = a[i] * a[i];
    sum += t;
  }
  return sum;
}
