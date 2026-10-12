#include <cassert>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using real = float;

static void init_vector(std::vector<real>& x) {
  for (real& v : x) v = static_cast<real>(drand48());
}

static void init_matrix(std::vector<real>& matrix, std::size_t rows,
                        std::size_t nnz) {
  const std::size_t n = rows * rows;
  std::vector<real> shuffled(n);
  std::srand(123);
  for (std::size_t i = 0; i < n; ++i) shuffled[i] = static_cast<real>(i);
  for (std::size_t i = n; i > 0; --i) {
    const std::size_t a = i - 1;
    const std::size_t b = static_cast<std::size_t>(std::rand()) % i;
    std::swap(shuffled[a], shuffled[b]);
  }
  for (std::size_t i = 0; i < n; ++i)
    matrix[i] = shuffled[i] >= nnz ? 0.0f : static_cast<real>(drand48() + 1.0);
}

static double error_rate(const std::vector<real>& a,
                         const std::vector<real>& b) {
  double diff = 0.0, sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    diff += std::fabs(static_cast<double>(a[i]) - b[i]);
    sum += std::fabs(static_cast<double>(b[i]));
  }
  return sum == 0.0 ? diff : diff / sum;
}

static long long dense_reference(int repeat, std::size_t rows,
                                 const std::vector<real>& x,
                                 const std::vector<real>& matrix,
                                 std::vector<real>& y) {
  const auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r)
    for (std::size_t i = 0; i < rows; ++i) {
      real sum = 0.0f;
      for (std::size_t j = 0; j < rows; ++j) sum += matrix[i * rows + j] * x[j];
      y[i] = sum;
    }
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now() - start)
      .count();
}

static long long csr_spmv(int repeat, std::size_t rows, const std::vector<real>& x,
                          const std::vector<real>& matrix, std::vector<real>& y) {
  std::vector<std::size_t> row(rows + 1), col;
  std::vector<real> values;
  for (std::size_t i = 0; i < rows; ++i) {
    row[i] = values.size();
    for (std::size_t j = 0; j < rows; ++j)
      if (matrix[i * rows + j] != 0.0f) {
        col.push_back(j); values.push_back(matrix[i * rows + j]);
      }
  }
  row[rows] = values.size();
  const auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r)
    for (std::size_t i = 0; i < rows; ++i) {
      real sum = 0.0f;
      for (std::size_t k = row[i]; k < row[i + 1]; ++k) sum += values[k] * x[col[k]];
      y[i] = sum;
    }
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now() - start)
      .count();
}

static long long coo_spmv(int repeat, std::size_t rows, const std::vector<real>& x,
                          const std::vector<real>& matrix, std::vector<real>& y) {
  std::vector<std::size_t> row, col;
  std::vector<real> values;
  for (std::size_t i = 0; i < rows; ++i)
    for (std::size_t j = 0; j < rows; ++j)
      if (matrix[i * rows + j] != 0.0f) {
        row.push_back(i); col.push_back(j); values.push_back(matrix[i * rows + j]);
      }
  const auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) {
    std::fill(y.begin(), y.end(), 0.0f);
    for (std::size_t k = 0; k < values.size(); ++k) y[row[k]] += values[k] * x[col[k]];
  }
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now() - start)
      .count();
}

int main(int argc, char** argv) {
  if (argc != 4) {
    std::printf("Usage %s <number of non-zero elements> <number of rows in a square matrix> <repeat>\n", argv[0]);
    return 1;
  }
  const std::size_t nnz = std::strtoull(argv[1], nullptr, 10);
  const std::size_t rows = std::strtoull(argv[2], nullptr, 10);
  const int repeat = std::atoi(argv[3]);
  if (nnz == 0 || rows == 0 || repeat <= 0 || nnz > rows * rows) return 1;

  std::vector<real> matrix(rows * rows), x(rows), reference(rows), y(rows);
  srand48(1 << 12);
  init_matrix(matrix, rows, nnz);
  init_vector(x);
  const long long ref_ns = dense_reference(repeat, rows, x, matrix, reference);
  std::printf("Number of non-zero elements: %zu\nNumber of rows in a square matrix: %zu\nSparsity: %f%%\n", nnz, rows, (rows * rows - nnz) * 100.0 / (rows * rows));
  std::printf("Average reference execution time (ms): %f\n", ref_ns * 1e-6 / repeat);

  const long long csr_ns = csr_spmv(repeat, rows, x, matrix, y);
  const double csr_error = error_rate(y, reference);
  std::printf("Average kernel (CSR) execution time (ms): %f\nError rate: %f\n", csr_ns * 1e-6 / repeat, csr_error);
  const long long coo_ns = coo_spmv(repeat, rows, x, matrix, y);
  const double coo_error = error_rate(y, reference);
  std::printf("Average kernel (COO) execution time (ms): %f\nError rate: %f\n", coo_ns * 1e-6 / repeat, coo_error);
  if (csr_error > 1e-5 || coo_error > 1e-5) { std::puts("FAIL"); return 1; }
  std::puts("PASS");
  return 0;
}
