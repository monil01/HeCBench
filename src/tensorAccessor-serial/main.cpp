#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 4) {
    std::printf("Usage: %s <number of rows> <number of columns> <repeat>\n", argv[0]);
    return 1;
  }
  const int64_t rows = std::atoll(argv[1]);
  const int64_t cols = std::atoll(argv[2]);
  const int repeat = std::atoi(argv[3]);
  std::vector<float> matrix(static_cast<size_t>(rows * cols));
  std::vector<float> vector(static_cast<size_t>(cols));
  std::vector<float> result(static_cast<size_t>(rows));
  std::vector<float> reference(static_cast<size_t>(rows));
  std::srand(123);
  for (float& value : matrix) value = std::rand() / static_cast<float>(RAND_MAX);
  for (float& value : vector) value = std::rand() / static_cast<float>(RAND_MAX);
  for (int64_t i = 0; i < rows; ++i)
    for (int64_t j = 0; j < cols; ++j) reference[i] += matrix[i * cols + j] * vector[j];

  std::printf("Warmup..\n");
  for (int i = 0; i < repeat; ++i)
    for (int64_t row = 0; row < rows; ++row) {
      float sum = 0.0f;
      for (int64_t col = 0; col < cols; ++col) sum += matrix[row * cols + col] * vector[col];
      result[row] = sum;
    }
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i)
    for (int64_t row = 0; row < rows; ++row) {
      float sum = 0.0f;
      for (int64_t col = 0; col < cols; ++col) sum += matrix[row * cols + col] * vector[col];
      result[row] = sum;
    }
  auto end = std::chrono::steady_clock::now();
  double raw_us = std::chrono::duration<double, std::micro>(end - start).count() / repeat;
  std::printf("Average execution time of raw_accessor_kernel: %f (us)\n", raw_us);
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i)
    for (int64_t row = 0; row < rows; ++row) {
      float sum = 0.0f;
      for (int64_t col = 0; col < cols; ++col) sum += matrix[row * cols + col] * vector[col];
      result[row] = sum;
    }
  end = std::chrono::steady_clock::now();
  double accessor_us = std::chrono::duration<double, std::micro>(end - start).count() / repeat;
  std::printf("Average execution time of tensor_packed_accessor_kernel: %f (us)\n", accessor_us);
  bool ok = true;
  for (int64_t i = 0; i < rows; ++i)
    if (std::fabs(result[i] - reference[i]) > 1e-3f) { ok = false; break; }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
}
