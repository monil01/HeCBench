#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static void lb_keogh_serial(const float *subject,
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

static void reference(const float *subject,
                      const float *avgs,
                      const float *stds,
                      float *lb_keogh,
                      const float *zlower,
                      const float *zupper,
                      int M,
                      int N) {
  for (int idx = 0; idx < N - M + 1; ++idx) {
    float residues = 0.0f;
    float avg = avgs[idx];
    float std = stds[idx];

    for (int i = 0; i < M; ++i) {
      float value = (subject[idx + i] - avg) / std;
      float lower = value - zlower[i];
      float upper = value - zupper[i];
      residues += upper * upper * (upper > 0.0f) +
                  lower * lower * (lower < 0.0f);
    }

    lb_keogh[idx] = residues;
  }
}

int main(int argc, char *argv[]) {
  if (argc != 4) {
    std::printf("Usage: ./%s <query length> <subject length> <repeat>\n", argv[0]);
    return 1;
  }

  const int M = std::atoi(argv[1]);
  const int N = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);
  if (M <= 0 || N < M || repeat <= 0) {
    std::printf("query length must be positive, subject length >= query length, repeat > 0\n");
    return 1;
  }

  std::printf("Query length = %d\n", M);
  std::printf("Subject length = %d\n", N);

  int out_len = N - M + 1;
  float *subject = (float *)std::malloc((size_t)N * sizeof(float));
  float *lower = (float *)std::malloc((size_t)M * sizeof(float));
  float *upper = (float *)std::malloc((size_t)M * sizeof(float));
  float *lb = (float *)std::malloc((size_t)out_len * sizeof(float));
  float *lb_h = (float *)std::malloc((size_t)out_len * sizeof(float));
  float *avgs = (float *)std::malloc((size_t)out_len * sizeof(float));
  float *stds = (float *)std::malloc((size_t)out_len * sizeof(float));

  if (subject == NULL || lower == NULL || upper == NULL || lb == NULL ||
      lb_h == NULL || avgs == NULL || stds == NULL) {
    std::printf("allocation failed\n");
    std::free(subject);
    std::free(lower);
    std::free(upper);
    std::free(lb);
    std::free(lb_h);
    std::free(avgs);
    std::free(stds);
    return 1;
  }

  std::srand(123);
  for (int i = 0; i < N; ++i) subject[i] = (float)std::rand() / (float)RAND_MAX;
  for (int i = 0; i < out_len; ++i) avgs[i] = (float)std::rand() / (float)RAND_MAX;
  for (int i = 0; i < out_len; ++i) stds[i] = (float)std::rand() / (float)RAND_MAX;
  for (int i = 0; i < M; ++i) upper[i] = (float)std::rand() / (float)RAND_MAX;
  for (int i = 0; i < M; ++i) lower[i] = (float)std::rand() / (float)RAND_MAX;

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    lb_keogh_serial(subject, avgs, stds, lb, lower, upper, M, N);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (s)\n",
              (time * 1e-9f) / repeat);

  reference(subject, avgs, stds, lb_h, lower, upper, M, N);
  bool ok = true;
  for (int i = 0; i < out_len; ++i) {
    if (std::fabs(lb[i] - lb_h[i]) > 1e-2f) {
      std::printf("%d %f %f\n", i, lb[i], lb_h[i]);
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  std::free(subject);
  std::free(lower);
  std::free(upper);
  std::free(lb);
  std::free(lb_h);
  std::free(avgs);
  std::free(stds);
  return ok ? 0 : 1;
}
