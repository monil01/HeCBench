#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>

static void MRCGradient(const int N, const int* Y, const float* X1,
                        const float* X2, const float* dOutput,
                        const float margin, float* dX1, float* dX2)
{
  for (int i = 0; i < N; i++) {
    float dist = -Y[i] * (X1[i] - X2[i]) + margin;
    if (dist < 0.f) {
      dX1[i] = dX2[i] = 0.f;
    } else {
      dX1[i] = -Y[i] * dOutput[i];
      dX2[i] = Y[i] * dOutput[i];
    }
  }
}

static void MRCGradient2(const int N, const int* Y, const float* X1,
                         const float* X2, const float* dOutput,
                         const float margin, float* dX1, float* dX2)
{
  for (int i = 0; i < N; i++) {
    float y = (float)Y[i];
    float o = dOutput[i];
    float dist = -y * (X1[i] - X2[i]) + margin;
    dX1[i] = dist < 0.f ? 0.f : -y * o;
    dX2[i] = dist < 0.f ? 0.f : y * o;
  }
}

static void reference(const int N, const int* Y, const float* X1,
                      const float* X2, const float* dOutput,
                      const float margin, float* dX1, float* dX2)
{
  MRCGradient(N, Y, X1, X2, dOutput, margin, dX1, dX2);
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }
  const int length = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  if (length <= 0 || repeat <= 0) {
    std::printf("Invalid arguments\n");
    return 1;
  }

  size_t float_bytes = (size_t)length * sizeof(float);
  size_t int_bytes = (size_t)length * sizeof(int);

  float *h_X1  = (float*)std::malloc(float_bytes);
  float *h_X2  = (float*)std::malloc(float_bytes);
  float *h_O   = (float*)std::malloc(float_bytes);
  int   *h_Y   = (int*)std::malloc(int_bytes);
  float *h_dX1 = (float*)std::malloc(float_bytes);
  float *h_dX2 = (float*)std::malloc(float_bytes);
  float *r_dX1 = (float*)std::malloc(float_bytes);
  float *r_dX2 = (float*)std::malloc(float_bytes);

  if (!h_X1 || !h_X2 || !h_O || !h_Y || !h_dX1 || !h_dX2 || !r_dX1 || !r_dX2) {
    std::printf("Allocation failed\n");
    std::free(h_X1);
    std::free(h_X2);
    std::free(h_O);
    std::free(h_Y);
    std::free(h_dX1);
    std::free(h_dX2);
    std::free(r_dX1);
    std::free(r_dX2);
    return 1;
  }

  const float margin = 0.01f;
  std::default_random_engine g(123);
  std::uniform_real_distribution<float> distr(-2.f, 2.f);
  for (int i = 0; i < length; i++) {
    h_X1[i] = distr(g);
    h_X2[i] = distr(g);
    h_O[i] = distr(g);
    h_Y[i] = (distr(g) < 0.f) ? -1 : 1;
  }

  for (int i = 0; i < repeat; i++) {
    MRCGradient(length, h_Y, h_X1, h_X2, h_O, margin, h_dX1, h_dX2);
    MRCGradient2(length, h_Y, h_X1, h_X2, h_O, margin, h_dX1, h_dX2);
  }

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    MRCGradient(length, h_Y, h_X1, h_X2, h_O, margin, h_dX1, h_dX2);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of MRC kernel: %f (us)\n", (time * 1e-3) / repeat);

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    MRCGradient2(length, h_Y, h_X1, h_X2, h_O, margin, h_dX1, h_dX2);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of MRC2 kernel: %f (us)\n", (time * 1e-3) / repeat);

  reference(length, h_Y, h_X1, h_X2, h_O, margin, r_dX1, r_dX2);

  bool ok = true;
  for (int i = 0; i < length; i++) {
    if (std::fabs(h_dX1[i] - r_dX1[i]) > 1e-3f ||
        std::fabs(h_dX2[i] - r_dX2[i]) > 1e-3f) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  std::free(h_X1);
  std::free(h_X2);
  std::free(h_O);
  std::free(h_Y);
  std::free(h_dX1);
  std::free(h_dX2);
  std::free(r_dX1);
  std::free(r_dX2);

  return ok ? 0 : 1;
}
