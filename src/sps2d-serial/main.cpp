#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void init_matrix(float* matrix, int64_t num_rows, int64_t num_cols, int64_t nnz)
{
  const int64_t n = num_rows * num_cols;
  std::vector<float> d(static_cast<size_t>(n));

  std::srand(123);
  for (int64_t i = 0; i < n; i++) {
    d[static_cast<size_t>(i)] = static_cast<float>(i);
  }
  for (int64_t i = n; i > 0; i--) {
    const int64_t a = i - 1;
    const int64_t b = std::rand() % i;
    if (a != b) {
      const float t = d[static_cast<size_t>(a)];
      d[static_cast<size_t>(a)] = d[static_cast<size_t>(b)];
      d[static_cast<size_t>(b)] = t;
    }
  }

  srand48(123);
  for (int64_t i = 0; i < num_rows; i++) {
    for (int64_t j = 0; j < num_cols; j++) {
      const int64_t index = i * num_cols + j;
      matrix[static_cast<size_t>(index)] =
          (d[static_cast<size_t>(index)] >= nnz) ? 0.0f : static_cast<float>(drand48() + 1.0);
    }
  }
}

static void init_csr(int64_t* row_indices, float* values, int64_t* col_indices,
                     const float* matrix, int64_t num_rows, int64_t num_cols)
{
  row_indices[0] = 0;
  int64_t tmp = 0;
  for (int64_t i = 0; i < num_rows; i++) {
    for (int64_t j = 0; j < num_cols; j++) {
      const int64_t dense_index = i * num_cols + j;
      if (matrix[static_cast<size_t>(dense_index)] != 0.0f) {
        values[static_cast<size_t>(tmp)] = matrix[static_cast<size_t>(dense_index)];
        col_indices[static_cast<size_t>(tmp)] = j;
        tmp++;
      }
    }
    row_indices[static_cast<size_t>(i + 1)] = tmp;
  }
}

static void sparse_to_dense(const int64_t* row_offsets, const int64_t* columns,
                            const float* values, float* dense,
                            int64_t num_rows, int64_t num_cols)
{
  for (int64_t i = 0; i < num_rows * num_cols; i++) {
    dense[static_cast<size_t>(i)] = 0.0f;
  }

  for (int64_t row = 0; row < num_rows; row++) {
    for (int64_t p = row_offsets[static_cast<size_t>(row)];
         p < row_offsets[static_cast<size_t>(row + 1)]; p++) {
      const int64_t col = columns[static_cast<size_t>(p)];
      dense[static_cast<size_t>(row * num_cols + col)] = values[static_cast<size_t>(p)];
    }
  }
}

int main(int argc, char* argv[])
{
  if (argc != 5) {
    std::printf("The function converts a sparse matrix into a MxN dense matrix\n");
    std::printf("The sparse matrix is represented in CSR (Compressed Sparse Row) storage format\n");
    std::printf("Usage %s <M> <N> <nnz> <repeat>\n", argv[0]);
    std::printf("nnz is the number of non-zero elements\n");
    return 1;
  }

  const int64_t num_rows = std::atoll(argv[1]);
  const int64_t num_cols = std::atoll(argv[2]);
  const int64_t h_nnz = std::atoll(argv[3]);
  const int repeat = std::atoi(argv[4]);
  const int64_t dense_size = num_rows * num_cols;

  if (num_rows < 0 || num_cols < 0 || h_nnz < 0 || h_nnz > dense_size || repeat <= 0) {
    std::printf("Invalid arguments\n");
    return 1;
  }

  std::vector<float> h_dense(static_cast<size_t>(dense_size));
  std::vector<float> h_dense_result(static_cast<size_t>(dense_size));
  std::vector<float> h_csr_values(static_cast<size_t>(h_nnz));
  std::vector<int64_t> h_csr_columns(static_cast<size_t>(h_nnz));
  std::vector<int64_t> h_csr_offsets(static_cast<size_t>(num_rows + 1));

  std::printf("Initializing host matrices..\n");
  init_matrix(h_dense.data(), num_rows, num_cols, h_nnz);
  init_csr(h_csr_offsets.data(), h_csr_values.data(), h_csr_columns.data(),
           h_dense.data(), num_rows, num_cols);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    sparse_to_dense(h_csr_offsets.data(), h_csr_columns.data(), h_csr_values.data(),
                    h_dense_result.data(), num_rows, num_cols);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of SparseToDense_convert : %f (us)\n",
              (time * 1e-3f) / repeat);

  int correct = 1;
  int64_t nnz = 0;
  for (int64_t i = 0; i < dense_size; i++) {
    if (h_dense_result[static_cast<size_t>(i)] != 0.0f) {
      nnz++;
    }
    if (h_dense[static_cast<size_t>(i)] != h_dense_result[static_cast<size_t>(i)]) {
      std::printf("@%ld: %f != %f\n", static_cast<long>(i),
                  h_dense[static_cast<size_t>(i)], h_dense_result[static_cast<size_t>(i)]);
      correct = 0;
      break;
    }
  }

  if (nnz != h_nnz) {
    std::printf("nnz: %ld != %ld\n", static_cast<long>(h_nnz), static_cast<long>(nnz));
    correct = 0;
  }

  if (correct) {
    std::printf("sparse2dense_csr_example test PASSED\n");
  } else {
    std::printf("sparse2dense_csr_example test FAILED: wrong result\n");
  }

  return 0;
}
