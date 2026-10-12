#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

struct Csr {
  int rows = 0;
  int cols = 0;
  std::vector<int> offsets;
  std::vector<int> columns;
  std::vector<float> values;
};

static void init_matrix(std::vector<float>& matrix, int rows, int cols, int nnz) {
  const int count = rows * cols;
  std::vector<float> order(count);
  std::srand(123);
  for (int i = 0; i < count; ++i) order[i] = static_cast<float>(i);
  for (int i = count; i > 0; --i) {
    const int a = i - 1;
    const int b = std::rand() % i;
    std::swap(order[a], order[b]);
  }
  matrix.resize(count);
  for (int i = 0; i < count; ++i)
    matrix[i] = order[i] < nnz ? static_cast<float>(drand48() + 1.0) : 0.0f;
}

static Csr dense_to_csr(const std::vector<float>& matrix, int rows, int cols) {
  Csr out;
  out.rows = rows;
  out.cols = cols;
  out.offsets.reserve(rows + 1);
  out.offsets.push_back(0);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      const float value = matrix[i * cols + j];
      if (value != 0.0f) {
        out.columns.push_back(j);
        out.values.push_back(value);
      }
    }
    out.offsets.push_back(static_cast<int>(out.values.size()));
  }
  return out;
}

static Csr spmm(const Csr& a, const Csr& b) {
  Csr c;
  c.rows = a.rows;
  c.cols = b.cols;
  c.offsets.reserve(c.rows + 1);
  c.offsets.push_back(0);
  std::vector<float> accum(b.cols, 0.0f);
  std::vector<int> touched;
  std::vector<unsigned char> seen(b.cols, 0);
  for (int row = 0; row < a.rows; ++row) {
    touched.clear();
    for (int ap = a.offsets[row]; ap < a.offsets[row + 1]; ++ap) {
      const int brow = a.columns[ap];
      const float av = a.values[ap];
      for (int bp = b.offsets[brow]; bp < b.offsets[brow + 1]; ++bp) {
        const int col = b.columns[bp];
        if (!seen[col]) { seen[col] = 1; touched.push_back(col); }
        accum[col] += av * b.values[bp];
      }
    }
    std::sort(touched.begin(), touched.end());
    for (int col : touched) {
      if (accum[col] != 0.0f) {
        c.columns.push_back(col);
        c.values.push_back(accum[col]);
      }
      accum[col] = 0.0f;
      seen[col] = 0;
    }
    c.offsets.push_back(static_cast<int>(c.values.size()));
  }
  return c;
}

static bool verify(const Csr& got, const std::vector<float>& dense_a,
                   const std::vector<float>& dense_b, int m, int k, int n) {
  Csr expected;
  expected.rows = m; expected.cols = n; expected.offsets.push_back(0);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      double sum = 0.0;
      for (int x = 0; x < k; ++x) sum += dense_a[i * k + x] * dense_b[x * n + j];
      if (sum != 0.0) { expected.columns.push_back(j); expected.values.push_back(static_cast<float>(sum)); }
    }
    expected.offsets.push_back(static_cast<int>(expected.values.size()));
  }
  if (got.offsets != expected.offsets || got.columns != expected.columns || got.values.size() != expected.values.size()) return false;
  for (size_t i = 0; i < got.values.size(); ++i)
    if (std::fabs(got.values[i] - expected.values[i]) > 1e-2f) return false;
  return true;
}

int main(int argc, char** argv) {
  if (argc != 8) {
    std::printf("Single-precision sparse matrix-matrix multiplication into sparse matrix,\n");
    std::printf("Usage %s <M> <K> <N> <A_nnz> <B_nnz> <repeat> <verify>\n", argv[0]);
    return 1;
  }
  const int m = std::atoi(argv[1]), k = std::atoi(argv[2]), n = std::atoi(argv[3]);
  const int a_nnz = std::atoi(argv[4]), b_nnz = std::atoi(argv[5]);
  const int repeat = std::atoi(argv[6]), do_verify = std::atoi(argv[7]);
  if (m <= 0 || k <= 0 || n <= 0 || repeat <= 0 || a_nnz < 0 || b_nnz < 0 ||
      a_nnz > m * k || b_nnz > k * n) return 1;

  std::vector<float> dense_a, dense_b;
  init_matrix(dense_a, m, k, a_nnz);
  init_matrix(dense_b, k, n, b_nnz);
  const Csr a = dense_to_csr(dense_a, m, k);
  const Csr b = dense_to_csr(dense_b, k, n);
  Csr result;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) result = spmm(a, b);
  const auto end = std::chrono::steady_clock::now();
  const double us = std::chrono::duration<double, std::micro>(end - start).count();
  std::printf("Average execution time of SPMM compute: %f (us)\n", us / repeat);
  if (do_verify) {
    std::printf("Computing the reference SPMM results..\n");
    if (verify(result, dense_a, dense_b, m, k, n)) std::printf("spgemm_example test PASSED\n");
    else { std::printf("spgemm_example test FAILED: wrong result\n"); return 1; }
  }
  return 0;
}
