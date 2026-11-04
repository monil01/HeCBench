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
                               const half *bx, const half *by, size_t size,
                               size_t grid = 0)
{
  if (!grid) grid = (size + NUM_OF_THREADS - 1) / NUM_OF_THREADS;
  float result = 0.f;
  for (size_t team = 0; team < grid; ++team) {
    half sh_x[NUM_OF_THREADS] = {}, sh_y[NUM_OF_THREADS] = {};
    for (size_t lane = 0; lane < NUM_OF_THREADS; ++lane) {
      half sx = 0, sy = 0;
      for (size_t i = team * NUM_OF_THREADS + lane; i < size;
           i += grid * NUM_OF_THREADS) {
        sx += ax[i] * bx[i];
        sy += ay[i] * by[i];
      }
      sh_x[lane] = sx;
      sh_y[lane] = sy;
    }
    // Each phase serializes one original shared-memory/barrier tree level.
    for (size_t width = NUM_OF_THREADS / 2; width; width /= 2) {
      for (size_t lane = 0; lane < width; ++lane) {
        sh_x[lane] += sh_x[lane + width];
        sh_y[lane] += sh_y[lane + width];
      }
    }
    result += (float)sh_x[0] + (float)sh_y[0];
  }
  return result;
}

static float kernel_fp32_accum(const half *ax, const half *ay,
                               const half *bx, const half *by, size_t size,
                               size_t grid = 0)
{
  if (!grid) grid = (size + NUM_OF_THREADS - 1) / NUM_OF_THREADS;
  float result = 0.f;
  for (size_t team = 0; team < grid; ++team) {
    float sh_x[NUM_OF_THREADS] = {}, sh_y[NUM_OF_THREADS] = {};
    for (size_t lane = 0; lane < NUM_OF_THREADS; ++lane) {
      float sx = 0.f, sy = 0.f;
      for (size_t i = team * NUM_OF_THREADS + lane; i < size;
           i += grid * NUM_OF_THREADS) {
        sx += (float)ax[i] * (float)bx[i];
        sy += (float)ay[i] * (float)by[i];
      }
      sh_x[lane] = sx;
      sh_y[lane] = sy;
    }
    for (size_t width = NUM_OF_THREADS / 2; width; width /= 2) {
      for (size_t lane = 0; lane < width; ++lane) {
        sh_x[lane] += sh_x[lane + width];
        sh_y[lane] += sh_y[lane + width];
      }
    }
    result += sh_x[0] + sh_y[0];
  }
  return result;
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
