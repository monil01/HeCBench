#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

template <typename T>
void transpose(int nrow, int ncol, int repeat) {
  int error = 0;
  const size_t size = static_cast<size_t>(nrow) * static_cast<size_t>(ncol);
  const size_t size_byte = size * sizeof(T);

  T *matrix = static_cast<T *>(std::malloc(size_byte));
  T *matrixT = static_cast<T *>(std::malloc(size_byte));
  T *serial_matrixT = static_cast<T *>(std::malloc(size_byte));
  if (!matrix || !matrixT || !serial_matrixT) {
    std::printf("Error: allocation failed\n");
    std::free(serial_matrixT);
    std::free(matrixT);
    std::free(matrix);
    std::printf("FAIL\n");
    return;
  }

  for (size_t i = 0; i < size; i++) {
    matrix[i] = static_cast<T>(std::rand() % 13);
  }

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < nrow; i++) {
    for (int j = 0; j < ncol; j++) {
      matrixT[static_cast<size_t>(j) * nrow + i] =
          matrix[static_cast<size_t>(i) * ncol + j];
    }
  }
  auto end = std::chrono::steady_clock::now();
  double time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Host: serial matrix transpose time = %f (ms)\n", time * 1e-6f);

  time = 0.0;
  const int warmup = 4;
  for (int i = 0; i < repeat + warmup; i++) {
    if (i >= warmup) {
      start = std::chrono::steady_clock::now();
    }
    for (int row = 0; row < nrow; row++) {
      for (int col = 0; col < ncol; col++) {
        serial_matrixT[static_cast<size_t>(col) * nrow + row] =
            matrix[static_cast<size_t>(row) * ncol + col];
      }
    }
    if (i >= warmup) {
      end = std::chrono::steady_clock::now();
      time +=
          std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
              .count();
    }
  }

  const double average_ms = repeat > 0 ? (time * 1e-6f) / repeat : 0.0;
  std::printf("Device: average matrix transpose time = %f (ms)\n", average_ms);

  if (std::memcmp(serial_matrixT, matrixT, size_byte) != 0) {
    error = 1;
  }

  std::printf("%s\n", error ? "FAIL" : "PASS");

  std::free(serial_matrixT);
  std::free(matrixT);
  std::free(matrix);
}

int main(int argc, char *argv[]) {
  if (argc != 4) {
    std::printf("Usage %s <matrix row> <matrix col> <repeat>\n", argv[0]);
    return 1;
  }

  int nrow = std::atoi(argv[1]);
  int ncol = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);
  if (nrow <= 0 || ncol <= 0 || repeat < 0) {
    std::printf("Error: invalid inputs\n");
    return 1;
  }

  std::printf("----------------FP32 transpose matrix (%d x %d)----------------\n",
              nrow, ncol);
  transpose<float>(nrow, ncol, repeat);

  std::printf("----------------FP64 transpose matrix (%d x %d)----------------\n",
              nrow, ncol);
  transpose<double>(nrow, ncol, repeat);

  return 0;
}
