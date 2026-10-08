#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define NUM_OF_BLOCKS (1024 * 1024)
#define NUM_OF_THREADS 128
#define EXPECTED 65504.f

typedef _Float16 half;

static void generate_input(half *x, half *y, size_t size)
{
  float val = (float)std::sqrt(32752.0 / (double)size);
  for (size_t i = 0; i < size; ++i) {
    x[i] = (half)val;
    y[i] = (half)val;
  }
}

static float kernel_fp16_accum(const half *ax, const half *ay,
                               const half *bx, const half *by, size_t size)
{
  half sx = 0;
  half sy = 0;
  for (size_t i = 0; i < size; ++i) {
    sx = (half)(sx + (half)(ax[i] * bx[i]));
    sy = (half)(sy + (half)(ay[i] * by[i]));
  }
  return (float)sx + (float)sy;
}

static float kernel_fp32_accum(const half *ax, const half *ay,
                               const half *bx, const half *by, size_t size)
{
  float sx = 0.f;
  float sy = 0.f;
  for (size_t i = 0; i < size; ++i) {
    sx += (float)ax[i] * (float)bx[i];
    sy += (float)ay[i] * (float)by[i];
  }
  return sx + sy;
}

static half dot_product(const half *ax, const half *ay,
                        const half *bx, const half *by, size_t size)
{
  float dot = 0.f;
  for (size_t i = 0; i < size; ++i) {
    dot += (float)(ax[i] * bx[i]) + (float)(ay[i] * by[i]);
  }
  return (half)dot;
}

int main(int argc, char *argv[])
{
  if (argc < 2 || argc > 3) {
    std::printf("Usage: %s <repeat> [elements]\n", argv[0]);
    return 1;
  }
  const int repeat = std::atoi(argv[1]);
  const size_t size = (argc == 3) ? (size_t)std::atoll(argv[2])
                                  : (size_t)NUM_OF_BLOCKS * NUM_OF_THREADS;
  if (repeat <= 0 || size == 0) return 1;

  half *ax = (half*)std::malloc(size * sizeof(half));
  half *ay = (half*)std::malloc(size * sizeof(half));
  half *bx = (half*)std::malloc(size * sizeof(half));
  half *by = (half*)std::malloc(size * sizeof(half));
  if (!ax || !ay || !bx || !by) return 2;

  generate_input(ax, ay, size);
  generate_input(bx, by, size);
  std::printf("\nNumber of elements in the vectors is %zu\n", size * 2);

  float result = 0.f;
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) result = kernel_fp16_accum(ax, ay, bx, by, size);
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel1 execution time %f (us)\n", (time * 1e-3f) / repeat);
  std::printf("Error rate: %e\n", std::fabs(result - EXPECTED) / EXPECTED);

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) result = kernel_fp32_accum(ax, ay, bx, by, size);
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel2 execution time %f (us)\n", (time * 1e-3f) / repeat);
  std::printf("Error rate: %e\n", std::fabs(result - EXPECTED) / EXPECTED);

  half dot_result = 0;
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) dot_result = dot_product(ax, ay, bx, by, size);
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel (dot reduction) execution time %f (us)\n", (time * 1e-3f) / repeat);
  std::printf("Error rate: %e\n", std::fabs((float)dot_result - EXPECTED) / EXPECTED);

  bool ok = std::fabs(kernel_fp32_accum(ax, ay, bx, by, size) - EXPECTED) / EXPECTED < 1e-3f;
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  std::free(ax); std::free(ay); std::free(bx); std::free(by);
  return ok ? 0 : 3;
}
