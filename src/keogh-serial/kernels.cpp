#include "kernels.h"
// Original serial/OMP inner arithmetic, unchanged and separately compiled.
void lb_keogh_serial(const float *subject,
                            const float *avgs,
                            const float *stds,
                            float *lb_keogh,
                            const float *lower_bound,
                            const float *upper_bound,
                            int M,
                            int N) {
  for (int idx = 0; idx < N - M + 1; ++idx) {
    float residues = 0.0f;
    float avg = avgs[idx];
    float std = stds[idx];

    for (int i = 0; i < M; ++i) {
      float value = (subject[idx + i] - avg) / std;
      float lower = value - lower_bound[i];
      float upper = value - upper_bound[i];
      residues += upper * upper * (upper > 0.0f) +
                  lower * lower * (lower < 0.0f);
    }

    lb_keogh[idx] = residues;
  }
}
