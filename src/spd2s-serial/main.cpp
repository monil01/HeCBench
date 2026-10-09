#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void init_matrix(std::vector<float> &matrix, int64_t num_rows,
                        int64_t num_cols, int64_t nnz) {
  const int64_t n = num_rows * num_cols;
  std::vector<float> order(n);

  std::srand(123);
  for (int64_t i = 0; i < n; ++i) {
    order[i] = static_cast<float>(i);
  }
  for (int64_t i = n; i > 0; --i) {
    const int64_t a = i - 1;
    const int64_t b = std::rand() % i;
    if (a != b) {
      std::swap(order[a], order[b]);
    }
  }

  srand48(123);
  for (int64_t i = 0; i < num_rows; ++i) {
    for (int64_t j = 0; j < num_cols; ++j) {
      const int64_t idx = i * num_cols + j;
      matrix[idx] = (order[idx] >= nnz) ? 0.0f
                                        : static_cast<float>(drand48() + 1.0);
    }
  }
}

static void dense_to_csr(const std::vector<float> &matrix, int64_t num_rows,
                         int64_t num_cols, std::vector<int64_t> &row_offsets,
                         std::vector<float> &values,
                         std::vector<int64_t> &columns) {
  row_offsets.assign(num_rows + 1, 0);
  values.clear();
  columns.clear();

  for (int64_t i = 0; i < num_rows; ++i) {
    for (int64_t j = 0; j < num_cols; ++j) {
      const float v = matrix[i * num_cols + j];
      if (v != 0.0f) {
        values.push_back(v);
        columns.push_back(j);
      }
    }
    row_offsets[i + 1] = static_cast<int64_t>(values.size());
  }
}

int main(int argc, char *argv[]) {
  if (argc != 5) {
    std::printf("The function converts a dense MxN matrix into a sparse matrix\n");
    std::printf("The sparse matrix is represented in CSR (Compressed Sparse Row) storage format\n");
    std::printf("Usage %s <M> <N> <nnz> <repeat>\n", argv[0]);
    std::printf("nnz is the number of non-zero elements\n");
    return 1;
  }

  const int64_t num_rows = std::atoll(argv[1]);
  const int64_t num_cols = std::atoll(argv[2]);
  const int64_t expected_nnz = std::atoll(argv[3]);
  const int repeat = std::atoi(argv[4]);

  if (num_rows <= 0 || num_cols <= 0 || expected_nnz < 0 || repeat <= 0 ||
      expected_nnz > num_rows * num_cols) {
    std::printf("Invalid arguments\n");
    return 1;
  }

  std::vector<float> dense(static_cast<size_t>(num_rows * num_cols));
  std::vector<int64_t> ref_offsets;
  std::vector<float> ref_values;
  std::vector<int64_t> ref_columns;
  std::vector<int64_t> csr_offsets;
  std::vector<float> csr_values;
  std::vector<int64_t> csr_columns;

  std::printf("Initializing host matrices..\n");
  init_matrix(dense, num_rows, num_cols, expected_nnz);
  dense_to_csr(dense, num_rows, num_cols, ref_offsets, ref_values, ref_columns);

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    dense_to_csr(dense, num_rows, num_cols, csr_offsets, csr_values,
                 csr_columns);
  }
  const auto end = std::chrono::steady_clock::now();
  const auto elapsed_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of DenseToSparse_convert : %f (us)\n",
              (elapsed_ns * 1e-3) / repeat);

  bool correct = true;
  const int64_t nnz = static_cast<int64_t>(csr_values.size());
  if (expected_nnz != nnz) {
    std::printf("nnz: %ld != %ld\n", static_cast<long>(expected_nnz),
                static_cast<long>(nnz));
    correct = false;
  }

  for (int64_t i = 0; correct && i < num_rows + 1; ++i) {
    if (csr_offsets[static_cast<size_t>(i)] !=
        ref_offsets[static_cast<size_t>(i)]) {
      std::printf("rowidx: @%ld %ld != %ld\n", static_cast<long>(i),
                  static_cast<long>(csr_offsets[static_cast<size_t>(i)]),
                  static_cast<long>(ref_offsets[static_cast<size_t>(i)]));
      correct = false;
    }
  }

  std::sort(csr_columns.begin(), csr_columns.end());
  std::sort(csr_values.begin(), csr_values.end());
  std::sort(ref_columns.begin(), ref_columns.end());
  std::sort(ref_values.begin(), ref_values.end());

  for (int64_t i = 0; correct && i < nnz; ++i) {
    if (csr_columns[static_cast<size_t>(i)] !=
        ref_columns[static_cast<size_t>(i)]) {
      std::printf("colidx: @%ld %ld != %ld\n", static_cast<long>(i),
                  static_cast<long>(csr_columns[static_cast<size_t>(i)]),
                  static_cast<long>(ref_columns[static_cast<size_t>(i)]));
      correct = false;
    }
  }
  for (int64_t i = 0; correct && i < nnz; ++i) {
    if (csr_values[static_cast<size_t>(i)] !=
        ref_values[static_cast<size_t>(i)]) {
      std::printf("value: @%ld %f != %f\n", static_cast<long>(i),
                  csr_values[static_cast<size_t>(i)],
                  ref_values[static_cast<size_t>(i)]);
      correct = false;
    }
  }

  if (correct) {
    std::printf("dense2sparse_csr_example test PASSED\n");
    std::printf("PASS\n");
  } else {
    std::printf("dense2sparse_csr_example test FAILED: wrong result\n");
    std::printf("FAIL\n");
  }

  return 0;
}
