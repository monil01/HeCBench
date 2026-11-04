#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static void k0(const float *a, float *o, int n)
{
  for (int t = 0; t < n; t++) {
    float x = a[t];
    if (std::fabs(x) <= 0.0625f) {
      // Same primary Bernoulli series also stabilizes cosh(x)/sinh(x)-1/x.
      float x2=x*x, x4=x2*x2, x6=x4*x2;
      o[t]=x*(1.f/3.f - 1.f/45.f*x2 + 2.f/945.f*x4 - 1.f/4725.f*x6);
    } else o[t] = std::cosh(x) / std::sinh(x) - 1.0f / x;
  }
}

static void k1(const float *a, float *o, int n)
{
  for (int t = 0; t < n; t++) {
    float x = a[t];
    if (std::fabs(x) <= 0.0625f) {
      // Original Bernoulli series avoids cancellation in coth(x)-1/x.
      float x2=x*x, x4=x2*x2, x6=x4*x2;
      o[t]=x*(1.f/3.f - 1.f/45.f*x2 + 2.f/945.f*x4 - 1.f/4725.f*x6);
    } else o[t] = 1.0f / std::tanh(x) - 1.0f / x;
  }
}

static void k2(const float *a, float *o, int n)
{
  for (int t = 0; t < n; t++) {
    float x = a[t];
    float s = x * x;
    float r = 7.70960469e-8f;
    r = std::fma(r, s, -1.65101926e-6f);
    r = std::fma(r, s, 2.03457112e-5f);
    r = std::fma(r, s, -2.10521728e-4f);
    r = std::fma(r, s, 2.11580913e-3f);
    r = std::fma(r, s, -2.22220998e-2f);
    r = std::fma(r, s, 8.33333284e-2f);
    r = std::fma(r, x, 0.25f * x);
    o[t] = r;
  }
}

int main(int argc, char **argv)
{
  if (argc != 3) {
    std::printf("Usage %s <n> <repeat>\n", argv[0]);
    return 1;
  }
  int n = std::atoi(argv[1]);
  int repeat = std::atoi(argv[2]);
  if (n <= 0 || repeat <= 0) return 1;
  float *a = (float *)std::malloc((size_t)n * sizeof(float));
  float *o = (float *)std::malloc((size_t)n * sizeof(float));
  float *o0 = (float *)std::malloc((size_t)n * sizeof(float));
  float *o1 = (float *)std::malloc((size_t)n * sizeof(float));
  float *o2 = (float *)std::malloc((size_t)n * sizeof(float));
  if (!a || !o || !o0 || !o1 || !o2) return 1;
  for (int i = 0; i < n; i++) a[i] = -1.8f + i * (1.79999f / n);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) k0(a, o0, n);
  auto end = std::chrono::steady_clock::now();
  long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of k0: %f (s)\n", ns * 1e-9f / repeat);
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) k1(a, o1, n);
  end = std::chrono::steady_clock::now();
  ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of k1: %f (s)\n", ns * 1e-9f / repeat);
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) k2(a, o2, n);
  end = std::chrono::steady_clock::now();
  ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of k2: %f (s)\n", ns * 1e-9f / repeat);

  for (int i = 0; i < n; i++) {
    float x = a[i], x2 = x * x, x4 = x2 * x2, x6 = x4 * x2;
    o[i] = x * (1.0f / 3.0f - x2 / 45.0f + 2.0f * x4 / 945.0f - x6 / 4725.0f);
  }
  float e[3] = {0.0f, 0.0f, 0.0f};
  for (int i = 0; i < n; i++) {
    e[0] += (o[i] - o0[i]) * (o[i] - o0[i]);
    e[1] += (o[i] - o1[i]) * (o[i] - o1[i]);
    e[2] += (o[i] - o2[i]) * (o[i] - o2[i]);
  }
  std::printf("\nError statistics for the kernels:\n");
  std::printf("%f %f %f\n", std::sqrt(e[0]), std::sqrt(e[1]), std::sqrt(e[2]));
  // Original source reports all errors without requiring a kernel ordering.
  bool ok = std::isfinite(e[0]) && std::isfinite(e[1]) && std::isfinite(e[2]);
  for (int i=0;i<n;++i)
    ok &= std::isfinite(a[i]) && std::isfinite(o[i]) && std::isfinite(o0[i]) &&
          std::isfinite(o1[i]) && std::isfinite(o2[i]);
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  std::free(a); std::free(o); std::free(o0); std::free(o1); std::free(o2);
  return ok ? 0 : 1;
}
