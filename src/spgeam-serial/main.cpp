#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "utils.h"

static void csr_transpose(int A_num_rows, int A_num_cols, int A_nnz,
                          const int *A_offsets, const int *A_columns,
                          const float *A_values, int *B_offsets, int *B_rows,
                          float *B_values) {
  std::vector<int> counts(A_num_cols, 0);
  for (int i = 0; i < A_nnz; i++) {
    counts[A_columns[i]]++;
  }

  B_offsets[0] = 0;
  for (int i = 0; i < A_num_cols; i++) {
    B_offsets[i + 1] = B_offsets[i] + counts[i];
  }

  std::vector<int> next(B_offsets, B_offsets + A_num_cols);
  for (int row = 0; row < A_num_rows; row++) {
    for (int idx = A_offsets[row]; idx < A_offsets[row + 1]; idx++) {
      const int col = A_columns[idx];
      const int dest = next[col]++;
      B_rows[dest] = row;
      B_values[dest] = A_values[idx];
    }
  }
}

int main(int argc, char *argv[]) {
  int repeat = 1;

  if (argc != 6) {
    std::printf("The function performs an out-of-place transpose of a sparse matrix into a new one,");
    std::printf("where the input sparse matrix is represented in CSR (Compressed Sparse Row) storage format\n");
    std::printf("Usage %s <M> <K> <nnz> <repeat> <verify>\n", argv[0]);
    std::printf("Input matrix A: M * K\n");
    std::printf("Output matrix B: K * M\n");
    return 1;
  }

  int m, k, a_nnz, verify;

  m = std::atoi(argv[1]);
  k = std::atoi(argv[2]);
  a_nnz = std::atoi(argv[3]);
  repeat = std::atoi(argv[4]);
  verify = std::atoi(argv[5]);

  if (m <= 0 || k <= 0 || a_nnz < 0 || repeat < 0 ||
      static_cast<long long>(a_nnz) > static_cast<long long>(m) * k) {
    std::printf("Error: invalid inputs\n");
    return 1;
  }

  const int transpose = 1;

  const int A_num_rows = m;
  const int A_num_cols = k;
  const int A_nnz = a_nnz;
  const int B_nnz = a_nnz;
  const int B_num_rows = A_num_cols;
  const int B_num_cols = A_num_rows;
  const int lda = A_num_cols;
  const int ldb = B_num_cols;
  const int A_size = lda * A_num_rows;
  const int B_size = ldb * B_num_rows;

  float *hA = static_cast<float *>(
      std::malloc(static_cast<size_t>(A_size) * sizeof(float)));

  const size_t A_value_size_bytes = static_cast<size_t>(A_nnz) * sizeof(float);
  const size_t A_colidx_size_bytes = static_cast<size_t>(A_nnz) * sizeof(int);
  const size_t A_rowidx_size_bytes =
      static_cast<size_t>(A_num_rows + 1) * sizeof(int);

  float *hA_values = static_cast<float *>(std::malloc(A_value_size_bytes));
  int *hA_columns = static_cast<int *>(std::malloc(A_colidx_size_bytes));
  int *hA_offsets = static_cast<int *>(std::malloc(A_rowidx_size_bytes));

  const size_t B_value_size_bytes = static_cast<size_t>(B_nnz) * sizeof(float);
  const size_t B_rowidx_size_bytes = static_cast<size_t>(B_nnz) * sizeof(int);
  const size_t B_colidx_size_bytes =
      static_cast<size_t>(B_num_rows + 1) * sizeof(int);

  float *hB_values_tmp = static_cast<float *>(std::malloc(B_value_size_bytes));
  int *hB_rows_tmp = static_cast<int *>(std::malloc(B_rowidx_size_bytes));
  int *hB_offsets_tmp = static_cast<int *>(std::malloc(B_colidx_size_bytes));

  if (!hA || (A_nnz > 0 && (!hA_values || !hA_columns)) || !hA_offsets ||
      (B_nnz > 0 && (!hB_values_tmp || !hB_rows_tmp)) || !hB_offsets_tmp) {
    std::printf("Error: allocation failed\n");
    std::free(hB_offsets_tmp);
    std::free(hB_rows_tmp);
    std::free(hB_values_tmp);
    std::free(hA_offsets);
    std::free(hA_columns);
    std::free(hA_values);
    std::free(hA);
    return EXIT_FAILURE;
  }

  init_matrix(hA, A_num_rows, A_num_cols, A_nnz);
  init_csr(hA_offsets, hA_values, hA_columns, hA, A_num_rows, A_num_cols,
           A_nnz);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    csr_transpose(A_num_rows, A_num_cols, A_nnz, hA_offsets, hA_columns,
                  hA_values, hB_offsets_tmp, hB_rows_tmp, hB_values_tmp);
  }
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  const double average_us = repeat > 0 ? (time * 1e-3f) / repeat : 0.0;
  std::printf("Average execution time of cuSparse csr2cscEx2 : %f (us)\n",
              average_us);

  if (verify) {
    std::printf("Computing the reference results..\n");
    float *hB = static_cast<float *>(
        std::malloc(static_cast<size_t>(B_size) * sizeof(float)));
    float *hB_values = static_cast<float *>(std::malloc(B_value_size_bytes));
    int *hB_rows = static_cast<int *>(std::malloc(B_rowidx_size_bytes));
    int *hB_offsets = static_cast<int *>(std::malloc(B_colidx_size_bytes));

    if (!hB || (B_nnz > 0 && (!hB_values || !hB_rows)) || !hB_offsets) {
      std::printf("Error: allocation failed\n");
      std::free(hB_offsets);
      std::free(hB_rows);
      std::free(hB_values);
      std::free(hB);
      std::free(hB_offsets_tmp);
      std::free(hB_rows_tmp);
      std::free(hB_values_tmp);
      std::free(hA_offsets);
      std::free(hA_columns);
      std::free(hA_values);
      std::free(hA);
      return EXIT_FAILURE;
    }

    transpose_dense(hA, hB, A_num_cols, A_num_rows, transpose);
    init_csr(hB_offsets, hB_values, hB_rows, hB, B_num_rows, B_num_cols,
             B_nnz);

    int correct = 1;
    for (int i = 0; i < B_num_rows + 1; i++) {
      if (hB_offsets_tmp[i] != hB_offsets[i]) {
        correct = 0;
        break;
      }
    }
    for (int i = 0; i < B_nnz; i++) {
      if (hB_rows_tmp[i] != hB_rows[i] ||
          std::fabs(hB_values_tmp[i] - hB_values[i]) > 1e-2f) {
        correct = 0;
        break;
      }
    }

    std::free(hB);
    std::free(hB_values);
    std::free(hB_rows);
    std::free(hB_offsets);

    if (correct) {
      std::printf("spgeam_example test PASSED\n");
    } else {
      std::printf("spgeam_example test FAILED: wrong result\n");
      std::free(hB_offsets_tmp);
      std::free(hB_rows_tmp);
      std::free(hB_values_tmp);
      std::free(hA_offsets);
      std::free(hA_columns);
      std::free(hA_values);
      std::free(hA);
      return EXIT_FAILURE;
    }
  }

  std::free(hB_offsets_tmp);
  std::free(hB_rows_tmp);
  std::free(hB_values_tmp);
  std::free(hA);
  std::free(hA_values);
  std::free(hA_columns);
  std::free(hA_offsets);
  return EXIT_SUCCESS;
}
