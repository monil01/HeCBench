#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void init_matrix(std::vector<float>& matrix, size_t rows, size_t cols, size_t nnz) {
  size_t n = rows * cols;
  std::vector<float> d(n);
  std::srand(123);
  for (size_t i = 0; i < n; ++i) d[i] = static_cast<float>(i);
  for (size_t i = n; i > 0; --i) {
    size_t a = i - 1, b = std::rand() % i;
    std::swap(d[a], d[b]);
  }
  srand48(123);
  for (size_t i = 0; i < n; ++i) matrix[i] = d[i] >= nnz ? 0.0f : static_cast<float>(drand48() + 1.0);
}

int main(int argc, char** argv) {
  if (argc != 5) {
    std::printf("The function computes the sum of a sparse vector and a dense vector in single-precision floating-point operations\n");
    std::printf("Usage %s <M> <N> <nnz> <repeat>\n", argv[0]);
    return 1;
  }
  size_t m = std::atol(argv[1]), n = std::atol(argv[2]), nnz = std::atol(argv[3]);
  int repeat = std::atoi(argv[4]);
  size_t size = m * n;
  std::vector<float> hA(size), hB(size), hY(size);
  std::printf("Initializing input matrices..\n");
  init_matrix(hA, m, n, nnz);
  init_matrix(hB, m, n, size);
  hY = hB;
  std::printf("Done\n");
  const float alpha = 1.0f, beta = 1.0f;
  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) for (size_t i = 0; i < size; ++i) hY[i] = beta * hY[i] + alpha * hA[i];
  auto end = std::chrono::steady_clock::now();
  auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  std::printf("Average execution time of SPAXPBY : %f (us)\n", (ns * 1e-3f) / repeat);
  std::printf("Computing the reference results..\n");
  for (int r = 0; r < repeat; ++r) for (size_t i = 0; i < size; ++i) hB[i] = alpha * hA[i] + beta * hB[i];
  std::printf("Done\n");
  bool correct = true;
  for (size_t i = 0; i < size; ++i) if (std::fabs(hY[i] - hB[i]) > 1e-2f) { correct = false; break; }
  std::printf("%s\n", correct ? "axpby_example test PASSED" : "axpby_example test FAILED: wrong result");
  return correct ? 0 : 1;
}
