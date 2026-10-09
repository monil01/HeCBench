#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

void init_matrix(float *matrix, int64_t num_rows, int64_t num_cols, int64_t nnz)
{
  int64_t n = num_rows * num_cols;
  std::vector<float> d(n);

  srand(123);
  for (int64_t i = 0; i < n; i++) {
    d[i] = static_cast<float>(i);
  }
  for (int64_t i = n; i > 0; i--) {
    int64_t a = i - 1;
    int64_t b = rand() % i;
    if (a != b) {
      float t = d[a];
      d[a] = d[b];
      d[b] = t;
    }
  }

  srand48(123);
  for (int64_t i = 0; i < num_rows; i++) {
    for (int64_t j = 0; j < num_cols; j++) {
      int64_t index = i * num_cols + j;
      matrix[index] = (d[index] >= nnz) ? 0.0f : static_cast<float>(drand48() + 1.0);
    }
  }
}

int count_nnz_per_row(const float *dense, int64_t num_rows, int64_t num_cols,
                      std::vector<int> &nnz_per_row)
{
  int nnz_total = 0;
  for (int64_t i = 0; i < num_rows; i++) {
    int row_nnz = 0;
    for (int64_t j = 0; j < num_cols; j++) {
      if (dense[i * num_cols + j] != 0.0f) {
        row_nnz++;
      }
    }
    nnz_per_row[i] = row_nnz;
    nnz_total += row_nnz;
  }
  return nnz_total;
}

int main(int argc, char *argv[])
{
  int repeat = 1;

  if (argc != 5) {
    printf("This function computes the number of nonzero elements per row or column");
    printf(" and the total number of nonzero elements in a dense matrix.\n");
    printf("Usage %s <M> <N> <nnz> <repeat>\n", argv[0]);
    printf("nnz is the number of non-zero elements\n");
    return 1;
  }

  int64_t m = atol(argv[1]);
  int64_t n = atol(argv[2]);
  int64_t h_nnz = atol(argv[3]);
  repeat = atoi(argv[4]);

  if (m <= 0 || n <= 0 || h_nnz < 0 || h_nnz > m * n || repeat < 1) {
    printf("Invalid arguments\n");
    return 1;
  }

  const int64_t num_rows = m;
  const int64_t num_cols = n;
  const int64_t dense_size = m * n;

  std::vector<float> h_dense(dense_size);

  printf("Initializing host matrices..\n");
  init_matrix(h_dense.data(), num_rows, num_cols, h_nnz);

  std::vector<int> nnzPerRowColumn(num_rows);
  int nnzTotal = 0;

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    nnzTotal = count_nnz_per_row(h_dense.data(), num_rows, num_cols, nnzPerRowColumn);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of cusparseSnnz : %f (us)\n",
         (time * 1e-3f) / repeat);

  int correct = 1;
  if (h_nnz != nnzTotal) {
    printf("nnz: %d != %d\n", static_cast<int>(h_nnz), nnzTotal);
    correct = 0;
    goto print_error;
  }

  for (int64_t i = 0; i < num_rows; i++) {
    int nnz = 0;
    for (int64_t j = 0; j < num_cols; j++) {
      if (h_dense[i * num_cols + j] != 0.0f) {
        nnz++;
      }
    }
    if (nnz != nnzPerRowColumn[i]) {
      printf("@row %ld %d != %d\n", i, nnz, nnzPerRowColumn[i]);
      correct = 0;
      goto print_error;
    }
  }

print_error:
  if (correct) {
    printf("sparse_nnz_example test PASSED\n");
  } else {
    printf("sparse_nnz_example test FAILED: wrong result\n");
  }

  return EXIT_SUCCESS;
}
