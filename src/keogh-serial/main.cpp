#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>

#include "kernels.h"
#include "reference.h"
#include "state_io.h"

static int positiveInt(const char *s) {
  errno=0; char *end=nullptr; long value=std::strtol(s,&end,10);
  return errno || end==s || *end || value<=0 || value>INT_MAX ? 0 : static_cast<int>(value);
}

int main(int argc, char *argv[]) {
  if (argc != 4) {
    std::printf("Usage: ./%s <query length> <subject length> <repeat>\n", argv[0]);
    return 1;
  }

  const int M = positiveInt(argv[1]);
  const int N = positiveInt(argv[2]);
  const int repeat = positiveInt(argv[3]);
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

  const int shape[]={M,N,repeat};
  saveState("shape.i32",shape,sizeof(shape));
  saveState("subject.f32",subject,static_cast<size_t>(N)*sizeof(float));
  saveState("avgs.f32",avgs,static_cast<size_t>(out_len)*sizeof(float));
  saveState("stds.f32",stds,static_cast<size_t>(out_len)*sizeof(float));
  saveState("lower.f32",lower,static_cast<size_t>(M)*sizeof(float));
  saveState("upper.f32",upper,static_cast<size_t>(M)*sizeof(float));

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    lb_keogh_serial(subject, avgs, stds, lb, lower, upper, M, N);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (s)\n",
              (time * 1e-9f) / repeat);

  reference(subject, avgs, stds, lb_h, lower, upper, M, N);
  saveState("result.f32",lb,static_cast<size_t>(out_len)*sizeof(float));
  saveState("source-reference.f32",lb_h,static_cast<size_t>(out_len)*sizeof(float));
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
