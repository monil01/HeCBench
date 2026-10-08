#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static void stddev_serial(float *std, const float *data, int d, int n,
                          bool sample) {
  int sample_size = sample ? n - 1 : n;
  for (int c = 0; c < d; c++) {
    float sum = 0.0f;
    for (int r = 0; r < n; r++) {
      float value = data[r * d + c];
      sum += value * value;
    }
    std[c] = sqrtf(sum / sample_size);
  }
}

int main(int argc, char *argv[]) {
  if (argc != 4) {
    std::printf("Usage: %s <D> <N> <repeat>\n", argv[0]);
    std::printf("D: number of columns of data (must be a multiple of 32)\n");
    std::printf("N: number of rows of data (at least one row)\n");
    return 1;
  }
  int d = std::atoi(argv[1]);
  int n = std::atoi(argv[2]);
  int repeat = std::atoi(argv[3]);
  bool sample = true;
  long input_size = (long)d * n;

  float *data = (float *)std::malloc((size_t)input_size * sizeof(float));
  float *std = (float *)std::malloc((size_t)d * sizeof(float));
  float *std_ref = (float *)std::malloc((size_t)d * sizeof(float));
  if (!data || !std || !std_ref) return 2;

  std::srand(123);
  for (int r = 0; r < n; r++) {
    for (int c = 0; c < d; c++) data[r * d + c] = std::rand() / (float)RAND_MAX;
  }

  stddev_serial(std, data, d, n, sample);
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) stddev_serial(std, data, d, n, sample);
  auto end = std::chrono::steady_clock::now();
  long time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of stddev kernels: %f (s)\n",
              (time * 1e-9f) / repeat);

  stddev_serial(std_ref, data, d, n, sample);
  bool ok = true;
  for (int i = 0; i < d; i++) {
    if (fabsf(std_ref[i] - std[i]) > 1e-3f) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  std::free(std_ref);
  std::free(std);
  std::free(data);
  return ok ? 0 : 1;
}
