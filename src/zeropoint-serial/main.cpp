#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

static void zero_point(const float *x_min, const float *x_max, int32_t qmin,
                       int32_t qmax, int size, bool preserve_sparsity,
                       float *scale, int32_t *zero_point) {
  for (int i = 0; i < size; i++) {
    float min_val = x_min[i];
    float max_val = x_max[i];

    if (min_val < 0 && max_val > 0 && preserve_sparsity) {
      int symmetric_qmin = -((qmax - qmin) / 2 + 1);
      int symmetric_qmax = (qmax - qmin) / 2;
      double max_scale = std::max(fabs(min_val / symmetric_qmin),
                                  fabs(max_val / symmetric_qmax));
      min_val = (float)(max_scale * symmetric_qmin);
      max_val = (float)(max_scale * symmetric_qmax);
    }

    min_val = std::min(min_val, 0.0f);
    max_val = std::max(max_val, 0.0f);
    scale[i] = (float)((static_cast<double>(max_val) - min_val) / (qmax - qmin));
    if (scale[i] == 0.0f || std::isinf(1.0f / scale[i])) scale[i] = 0.1f;

    double zero_point_from_min = qmin - min_val / static_cast<double>(scale[i]);
    double zero_point_from_max = qmax - max_val / static_cast<double>(scale[i]);
    double min_error = std::abs(qmin) + std::abs(min_val / static_cast<double>(scale[i]));
    double max_error = std::abs(qmax) + std::abs(max_val / static_cast<double>(scale[i]));
    double initial_zero_point =
        min_error < max_error ? zero_point_from_min : zero_point_from_max;

    if (min_val < 0 && max_val > 0 && preserve_sparsity) {
      initial_zero_point = static_cast<double>(qmin + qmax) / 2;
    }

    if (initial_zero_point < qmin) {
      zero_point[i] = qmin;
    } else if (initial_zero_point > qmax) {
      zero_point[i] = qmax;
    } else {
      zero_point[i] = (int32_t)nearbyint(initial_zero_point);
    }
  }
}

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <number of min/max values> <repeat>\n", argv[0]);
    return 1;
  }
  const int size = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  const int32_t qmin = -127;
  const int32_t qmax = 127;
  const bool preserve_sparsity = true;

  float *scale = (float *)std::malloc((size_t)size * sizeof(float));
  float *scale_ref = (float *)std::malloc((size_t)size * sizeof(float));
  int32_t *zp = (int32_t *)std::malloc((size_t)size * sizeof(int32_t));
  int32_t *zp_ref = (int32_t *)std::malloc((size_t)size * sizeof(int32_t));
  float *min = (float *)std::malloc((size_t)size * sizeof(float));
  float *max = (float *)std::malloc((size_t)size * sizeof(float));
  if (!scale || !scale_ref || !zp || !zp_ref || !min || !max) return 2;

  std::default_random_engine g(123);
  std::uniform_real_distribution<float> distr(-1.0f, 1.0f);
  for (int i = 0; i < size; i++) {
    min[i] = distr(g);
    max[i] = distr(g);
  }

  zero_point(min, max, qmin, qmax, size, preserve_sparsity, scale_ref, zp_ref);
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    zero_point(min, max, qmin, qmax, size, preserve_sparsity, scale, zp);
  }
  auto end = std::chrono::steady_clock::now();
  long time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of zero-point kernel: %f (us)\n",
              (time * 1e-3f) / repeat);

  bool ok = true;
  for (int i = 0; i < size; i++) {
    if (zp[i] != zp_ref[i] || fabsf(scale[i] - scale_ref[i]) > 1e-3f) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  std::free(zp);
  std::free(scale);
  std::free(zp_ref);
  std::free(scale_ref);
  std::free(min);
  std::free(max);
  return ok ? 0 : 1;
}
