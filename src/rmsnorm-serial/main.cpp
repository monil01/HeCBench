#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

static float* make_random_float(size_t n) {
  float* arr = (float*)std::malloc(n * sizeof(float));
  if (!arr) {
    std::fprintf(stderr, "allocation failed\n");
    std::exit(1);
  }
  for (size_t i = 0; i < n; i++) {
    arr[i] = std::rand() / (float)RAND_MAX * 2.0f - 1.0f;
  }
  return arr;
}

static void rmsnorm_forward_cpu(float* out, const float* inp, const float* gamma,
                                int64_t n, int64_t h, float eps) {
  for (int64_t t = 0; t < n; t++) {
    const float* x = inp + t * h;
    float m = 0.0f;
    for (int64_t i = 0; i < h; i++) {
      m += x[i] * x[i];
    }
    float s = 1.0f / std::sqrt(m / h + eps);
    float* out_t = out + t * h;
    for (int64_t i = 0; i < h; i++) {
      out_t[i] = x[i] * s * gamma[i];
    }
  }
}

static void rmsnorm_forward_kernel(const float* inp, const float* gamma, float* out,
                                   int64_t n, int64_t h, float eps, int) {
  rmsnorm_forward_cpu(out, inp, gamma, n, h, eps);
}

static void rmsnorm_forward_kernel2(const float* inp, const float* gamma, float* out,
                                    int64_t n, int64_t h, float eps, int) {
  for (int64_t t = 0; t < n; t++) {
    float m = 0.0f;
    for (int64_t i = 0; i < h; i++) {
      m += inp[t * h + i] * inp[t * h + i];
    }
    float s = 1.0f / std::sqrt(m / h + eps);
    for (int64_t i = 0; i < h; i++) {
      out[t * h + i] = inp[t * h + i] * s * gamma[i];
    }
  }
}

static void validate_result(const float* got, const float* ref, const char* name, size_t n,
                            float tolerance) {
  int faults = 0;
  for (size_t i = 0; i < n; i++) {
    if (!std::isfinite(ref[i])) continue;
    float t_eff = tolerance + std::fabs(ref[i]) * FLT_EPSILON;
    if (std::fabs(ref[i] - got[i]) > t_eff) {
      std::printf("Mismatch of %s at %zu: CPU_ref: %f vs serial: %f\n",
                  name, i, ref[i], got[i]);
      if (++faults >= 10) std::exit(1);
    }
  }
  if (faults) std::exit(1);
}

int main(int argc, char** argv) {
  if (argc != 4) {
    std::printf("Usage: %s <number of rows> <number of columns> <repeat>\n", argv[0]);
    return 1;
  }
  const int n = std::atoi(argv[1]);
  const int h = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);
  std::srand(0);

  size_t size = (size_t)n * h;
  float* inp = make_random_float(size);
  float* gamma = make_random_float(h);
  float* out = (float*)std::malloc(size * sizeof(float));
  float* d_out = (float*)std::malloc(size * sizeof(float));
  if (!out || !d_out) return 1;

  int block_sizes[] = {32, 64, 128, 256, 512, 1024};
  rmsnorm_forward_cpu(out, inp, gamma, n, h, 1e-5f);

  for (int block_size : block_sizes) {
    std::printf("Checking block size %d.\n", block_size);
    rmsnorm_forward_kernel(inp, gamma, d_out, n, h, 1e-5f, block_size);
    validate_result(d_out, out, "out", size, 1e-5f);
    rmsnorm_forward_kernel2(inp, gamma, d_out, n, h, 1e-5f, block_size);
    validate_result(d_out, out, "out", size, 1e-5f);
  }
  std::printf("All results match. Starting benchmarks.\n\n");

  for (int block_size : block_sizes) {
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < repeat; i++) {
      rmsnorm_forward_kernel(inp, gamma, d_out, n, h, 1e-5f, block_size);
    }
    auto stop = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float, std::milli> duration = stop - start;
    float elapsed_time = duration.count() / repeat;
    size_t memory_ops = (2 * size + h) * 4;
    float memory_bandwidth = memory_ops / elapsed_time / 1e6f;
    std::printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n",
                block_size, elapsed_time, memory_bandwidth);
  }

  std::printf("\n");
  for (int block_size : block_sizes) {
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < repeat; i++) {
      rmsnorm_forward_kernel2(inp, gamma, d_out, n, h, 1e-5f, block_size);
    }
    auto stop = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float, std::milli> duration = stop - start;
    float elapsed_time = duration.count() / repeat;
    size_t memory_ops = (2 * size + h) * 4;
    float memory_bandwidth = memory_ops / elapsed_time / 1e6f;
    std::printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n",
                block_size, elapsed_time, memory_bandwidth);
  }

  std::free(out);
  std::free(d_out);
  std::free(inp);
  std::free(gamma);
  std::printf("PASS\n");
  return 0;
}
