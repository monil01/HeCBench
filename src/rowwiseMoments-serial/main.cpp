#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

template <typename T>
void RowwiseMomentsKernel(int64_t rows, int64_t N, T eps, const T *X, T *mean,
                          T *rstd) {
  for (int64_t row = 0; row < rows; ++row) {
    T m = 0;
    T m2 = 0;
    int64_t count = 0;
    const int64_t base = row * N;
    for (int64_t j = 0; j < N; ++j) {
      count++;
      T x = X[base + j];
      T delta = x - m;
      m += delta / static_cast<T>(count);
      T new_delta = x - m;
      m2 += delta * new_delta;
    }
    T var = m2 / static_cast<T>(count);
    rstd[row] = static_cast<T>(1) / std::sqrt(var + eps);
    mean[row] = m;
  }
}

int main(int argc, char *argv[]) {
  if (argc != 7) {
    printf("Usage: %s <batch> <channel> <width> <height> <group> <repeat>\n",
           argv[0]);
    return 1;
  }
  const int N = atoi(argv[1]);
  const int C = atoi(argv[2]);
  const int W = atoi(argv[3]);
  const int H = atoi(argv[4]);
  const int G = atoi(argv[5]);
  const int repeat = atoi(argv[6]);

  const int64_t D = C / G;
  const float eps = 1e-6f;

  size_t input_size = static_cast<size_t>(N) * C * W * H;
  size_t output_size = static_cast<size_t>(N) * G;

  std::vector<float> X(input_size);
  std::vector<float> mean(output_size);
  std::vector<float> rstd(output_size);

  srand(123);
  for (size_t i = 0; i < input_size; i++) {
    X[i] = rand() / static_cast<float>(RAND_MAX);
  }

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    RowwiseMomentsKernel<float>(output_size, D * H * W, eps, X.data(),
                                mean.data(), rstd.data());
  }
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  printf("Average execution time of RowwiseMoments kernel: %f (us)\n",
         (time * 1e-3f) / repeat);

  double avg_rstd = 0.0;
  double avg_mean = 0.0;
  for (size_t i = 0; i < output_size; i++) {
    avg_mean += mean[i];
    avg_rstd += rstd[i];
  }
  avg_rstd /= output_size;
  avg_mean /= output_size;

  printf("Checksum: mean = %lf and rstd = %lf\n", avg_mean, avg_rstd);
  return 0;
}
