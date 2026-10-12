#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void init_matrix(std::vector<float>& matrix, int rows, int cols) {
  matrix.resize(static_cast<size_t>(rows) * cols);
  std::srand(123);
  std::vector<float> shuffled(matrix.size());
  for (size_t i = 0; i < shuffled.size(); ++i) shuffled[i] = static_cast<float>(i);
  for (size_t i = shuffled.size(); i > 0; --i) {
    const size_t j = static_cast<size_t>(std::rand()) % i;
    std::swap(shuffled[i - 1], shuffled[j]);
  }
  srand48(123);
  for (size_t i = 0; i < matrix.size(); ++i)
    matrix[i] = shuffled[i] >= rows * cols ? 0.0f : static_cast<float>(drand48() + 1.0);
}

static int init_lower(std::vector<float>& matrix, int m, int requested) {
  const long long capacity = static_cast<long long>(m) * (m + 1) / 2;
  const int nnz = std::max(m, std::min(requested, static_cast<int>(capacity)));
  matrix.assign(static_cast<size_t>(m) * m, 0.0f);
  const long long strict = static_cast<long long>(m) * (m - 1) / 2;
  int extra = nnz - m;
  std::srand(123);
  for (long long k = 0; k < strict && extra > 0; ++k) {
    if (std::rand() % (strict - k) < extra) {
      int row = static_cast<int>((1.0 + std::sqrt(1.0 + 8.0 * k)) / 2.0);
      while (static_cast<long long>(row) * (row - 1) / 2 > k) --row;
      while (static_cast<long long>(row + 1) * row / 2 <= k) ++row;
      const int col = static_cast<int>(k - static_cast<long long>(row) * (row - 1) / 2);
      matrix[static_cast<size_t>(row) * m + col] = 1.0f;
      --extra;
    }
  }
  srand48(123);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < i; ++j)
      if (matrix[static_cast<size_t>(i) * m + j] != 0.0f)
        matrix[static_cast<size_t>(i) * m + j] = static_cast<float>(drand48() + 1.0);
    matrix[static_cast<size_t>(i) * m + i] = static_cast<float>(drand48() + 1.0);
  }
  return nnz;
}

static void multiply_lower(const std::vector<float>& a, const std::vector<float>& x,
                           std::vector<float>& b, int m, int n) {
  b.resize(static_cast<size_t>(m) * n);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      double sum = 0.0;
      for (int k = 0; k <= i; ++k) sum += a[static_cast<size_t>(i) * m + k] * x[static_cast<size_t>(k) * n + j];
      b[static_cast<size_t>(i) * n + j] = static_cast<float>(sum);
    }
}

static void solve_lower(const std::vector<float>& a, const std::vector<float>& b,
                        std::vector<float>& x, int m, int n) {
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      double sum = b[static_cast<size_t>(i) * n + j];
      for (int k = 0; k < i; ++k) sum -= a[static_cast<size_t>(i) * m + k] * x[static_cast<size_t>(k) * n + j];
      x[static_cast<size_t>(i) * n + j] = static_cast<float>(sum / a[static_cast<size_t>(i) * m + i]);
    }
}

int main(int argc, char** argv) {
  if (argc != 6) {
    std::printf("The function solves a system of linear equations whose coefficients are represented in a sparse triangular matrix.\n");
    std::printf("The sparse matrix is represented in CSR (Compressed Sparse Row) storage format\n");
    std::printf("Usage %s <M> <N> <A_nnz> <repeat> <verify>\n", argv[0]);
    std::printf("SPSM (A, B, C) where (A: M * M, C: M * N, B: M * N)\n");
    return 1;
  }
  const int m = std::atoi(argv[1]), n = std::atoi(argv[2]);
  const int requested_nnz = std::atoi(argv[3]), repeat = std::max(1, std::atoi(argv[4]));
  const bool verify = std::atoi(argv[5]) != 0;
  std::vector<float> a, c, b, y;
  std::printf("Initializing host matrices..\n");
  init_lower(a, m, requested_nnz);
  init_matrix(c, m, n);
  b.resize(c.size());
  multiply_lower(a, c, b, m, n);
  y.resize(b.size());
  std::printf("Done\n");
  const auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) solve_lower(a, b, y, m, n);
  const auto end = std::chrono::steady_clock::now();
  const double us = std::chrono::duration<double, std::micro>(end - start).count() / repeat;
  std::printf("Average execution time of SpSM solve: %f (us)\n", us);
  if (verify) {
    std::printf("Checking results..\n");
    std::vector<float> check;
    multiply_lower(a, y, check, m, n);
    int correct = 1;
    for (size_t i = 0; i < b.size(); ++i) {
      if (std::fabs(b[i] - check[i]) > 1e-2f) {
        std::printf("@%zu %f != %f\n", i, b[i], check[i]);
        correct = 0;
        break;
      }
    }
    if (correct) std::printf("spsm_csr_example test PASSED\n");
    else std::printf("spsm_csr_example test FAILED: wrong result\n");
    return correct ? 0 : 1;
  }
  return 0;
}
