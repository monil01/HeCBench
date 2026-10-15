#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include "utils.h"
#include "reference.h"

// Canonical ascending-row serialization of OMP atomic updates. No parallel
// atomic ordering or measured GPU parity is implied.
static void compute_serial(const std::vector<float> &x, std::vector<float> &grad,
                           const Classification_Data_CRS &A,
                           float &total_obj_val, int &correct,
                           float *rows = nullptr) {
  for (int i = 0; i < A.m; ++i) {
    float xp = 0.f;
    for (int j = A.row_ptr[i]; j < A.row_ptr[i+1]; ++j)
      xp += A.values[j] * x[A.col_index[j]];
    float v = logf(1.f + expf(-xp * A.y_label[i]));
    total_obj_val += v;
    float prediction = 1.f / (1.f + expf(-xp));
    int t = (prediction >= 0.5f) ? 1 : -1;
    if (A.y_label[i] == t) ++correct;
    float accum = expf(-A.y_label[i] * xp);
    accum = accum / (1.f + accum);
    for (int j = A.row_ptr[i]; j < A.row_ptr[i+1]; ++j) {
      float temp = -accum * A.values[j] * A.y_label[i];
      grad[A.col_index[j]] += temp;
    }
    if (rows) {
      rows[4*i] = xp; rows[4*i+1] = v;
      rows[4*i+2] = prediction; rows[4*i+3] = accum;
    }
  }
}

static void write_actual(FILE *f, const void *p, size_t bytes) {
  if (f && fwrite(p, 1, bytes, f) != bytes) {
    perror("GD capture write"); std::exit(2);
  }
}

int main(int argc, const char *argv[]) {
  if (argc != 5) {
    printf("Usage: %s <path to file> <lambda> <alpha> <repeat>\n", argv[0]);
    return 1;
  }
  const float lambda = atof(argv[2]);
  const float alpha = atof(argv[3]);
  const double repeat_arg = atof(argv[4]);
  if (!std::isfinite(lambda) || !std::isfinite(alpha) ||
      !std::isfinite(repeat_arg) || repeat_arg < 1 ||
      repeat_arg > std::numeric_limits<int>::max()) return 1;
  const int iters = repeat_arg; // Original atof-to-int truncation.
  Classification_Data_CRS A;
  get_CRSM_from_svm(A, argv[1]);
  if (A.m <= 0 || A.n <= 0) return 1;
  for (int col : A.col_index) if (col < 0 || col >= A.n) return 1;
  std::vector<float> x(A.n, 0.f), grad(A.n);
  FILE *capture = nullptr;
  if (const char *path = getenv("GD_CAPTURE")) {
    capture = fopen(path, "wbx");
    if (!capture) { perror("GD capture exclusive open"); return 2; }
  }
  const int header[] = {0x47443131, A.m, A.n, (int)A.nzmax, iters};
  write_actual(capture, header, sizeof(header));
  write_actual(capture, &lambda, sizeof(lambda));
  write_actual(capture, &alpha, sizeof(alpha));
  write_actual(capture, A.row_ptr.data(), A.row_ptr.size()*sizeof(int));
  write_actual(capture, A.col_index.data(), A.col_index.size()*sizeof(int));
  write_actual(capture, A.values.data(), A.values.size()*sizeof(float));
  write_actual(capture, A.y_label.data(), A.y_label.size()*sizeof(int));
  std::vector<float> rows(capture ? 4*A.m : 0);
  float total_obj_val = 0.f, l2_norm = 0.f;
  int correct = 0;
  std::chrono::nanoseconds elapsed(0);
  auto overall_start = std::chrono::steady_clock::now();
  for (int k = 0; k < iters; ++k) {
    write_actual(capture, x.data(), x.size()*sizeof(float));
    auto start = std::chrono::steady_clock::now();
    total_obj_val = 0.f; correct = 0; l2_norm = 0.f;
    std::fill(grad.begin(), grad.end(), 0.f);
    compute_serial(x, grad, A, total_obj_val, correct,
                   capture ? rows.data() : nullptr);
    // All observations publish gradients before the feature-update stage.
    for (int i = 0; i < A.n; ++i) {
      l2_norm += x[i] * x[i];
      float g = grad[i] / (float)A.m + lambda * x[i];
      x[i] = x[i] - alpha * g;
    }
    elapsed += std::chrono::steady_clock::now() - start;
    write_actual(capture, rows.data(), rows.size()*sizeof(float));
    write_actual(capture, grad.data(), grad.size()*sizeof(float));
    write_actual(capture, &total_obj_val, sizeof(float));
    write_actual(capture, &l2_norm, sizeof(float));
    write_actual(capture, &correct, sizeof(int));
    write_actual(capture, x.data(), x.size()*sizeof(float));
  }
  if (!capture) elapsed = std::chrono::steady_clock::now() - overall_start;
  if (capture && fclose(capture)) { perror("GD capture close"); return 2; }
  printf("Training time takes %lf (s) for %d iterations\n\n",
         elapsed.count()*1e-9, iters);
  float obj_val = total_obj_val / (float)A.m + 0.5f * lambda * l2_norm;
  float train_error = 1.f - (correct/(float)A.m);
  printf("object value = %f train_error = %f\n", obj_val, train_error);
  // CUDA/OMP-offload host x stays zero; unlike host fallback, the reference
  // must not continue training from already-updated serial x.
  std::vector<float> host_x(A.n, 0.f);
  reference(A, host_x, grad, A.m, A.n, iters, alpha, lambda, obj_val, train_error);
  return 0; // Original native reference reports PASS/FAIL on stdout.
}
