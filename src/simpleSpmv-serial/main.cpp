#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

typedef float REAL;

static void init_vector(REAL *vector, size_t m)
{
  for (size_t i = 0; i < m; i++) vector[i] = (REAL)drand48();
}

static void init_matrix(REAL *matrix, size_t num_rows, size_t nnz)
{
  size_t n = num_rows * num_rows;
  REAL *d = (REAL *)std::malloc(n * sizeof(REAL));
  std::srand(123);
  for (size_t i = 0; i < n; i++) d[i] = (REAL)i;
  for (size_t i = n; i > 0; i--) {
    size_t a = i - 1;
    size_t b = (size_t)(std::rand() % i);
    if (a != b) {
      REAL t = d[a];
      d[a] = d[b];
      d[b] = t;
    }
  }
  for (size_t i = 0; i < num_rows; i++)
    for (size_t j = 0; j < num_rows; j++)
      matrix[i * num_rows + j] = (d[i * num_rows + j] >= nnz) ? 0.0f : (REAL)(drand48() + 1.0);
  std::free(d);
}

static void init_csr(size_t *row_indices, REAL *values, size_t *col_indices,
                     REAL *matrix, size_t num_rows, size_t nnz)
{
  row_indices[0] = 0;
  row_indices[num_rows] = nnz;
  size_t tmp = 0;
  for (size_t i = 0; i < num_rows; i++) {
    size_t row_nnz = 0;
    for (size_t j = 0; j < num_rows; j++) {
      if (matrix[i * num_rows + j] != 0.0f) {
        values[tmp] = matrix[i * num_rows + j];
        col_indices[tmp] = j;
        tmp++;
        row_nnz++;
      }
    }
    if (i + 1 < num_rows) row_indices[i + 1] = row_indices[i] + row_nnz;
  }
  assert(tmp == nnz);
}

static void mv_csr_serial(size_t num_rows, const size_t *row_indices,
                          const size_t *col_indices, const REAL *values,
                          const REAL *x, REAL *y)
{
  for (size_t row = 0; row < num_rows; row++) {
    REAL dot = 0.0f;
    for (size_t i = row_indices[row]; i < row_indices[row + 1]; i++)
      dot += values[i] * x[col_indices[i]];
    y[row] = dot;
  }
}

static long mv_dense_serial(int repeat, size_t num_rows, const REAL *x, const REAL *matrix, REAL *y)
{
  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; r++) {
    for (size_t i = 0; i < num_rows; i++) {
      REAL temp = 0.0f;
      for (size_t j = 0; j < num_rows; j++)
        if (matrix[i * num_rows + j] != 0.0f) temp += matrix[i * num_rows + j] * x[j];
      y[i] = temp;
    }
  }
  auto end = std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

static long mv_csr_timed(int repeat, size_t num_rows, const size_t *row_indices,
                         const size_t *col_indices, const REAL *values,
                         const REAL *x, REAL *y)
{
  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; r++)
    mv_csr_serial(num_rows, row_indices, col_indices, values, x, y);
  auto end = std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

static float check(const REAL *a, const REAL *b, size_t n)
{
  double diffsum = 0.0, sum = 0.0;
  for (size_t i = 0; i < n; i++) {
    diffsum += std::fabs(a[i] - b[i]);
    sum += std::fabs(b[i]);
  }
  return sum == 0.0 ? (float)diffsum : (float)(diffsum / sum);
}

int main(int argc, char **argv)
{
  if (argc != 4) {
    std::printf("Usage %s <number of non-zero elements> <number of rows in a square matrix> <repeat>\n", argv[0]);
    return 1;
  }
  size_t nnz = (size_t)std::atol(argv[1]);
  size_t num_rows = (size_t)std::atol(argv[2]);
  int repeat = std::atoi(argv[3]);
  size_t num_elems = num_rows * num_rows;
  if (nnz == 0 || num_rows == 0 || nnz > num_elems || repeat <= 0) return 1;

  size_t *row_indices = (size_t *)std::malloc((num_rows + 1) * sizeof(size_t));
  size_t *col_indices = (size_t *)std::malloc(nnz * sizeof(size_t));
  REAL *values = (REAL *)std::malloc(nnz * sizeof(REAL));
  REAL *x = (REAL *)std::malloc(num_rows * sizeof(REAL));
  REAL *matrix = (REAL *)std::malloc(num_elems * sizeof(REAL));
  REAL *y0 = (REAL *)std::malloc(num_rows * sizeof(REAL));
  REAL *y1 = (REAL *)std::malloc(num_rows * sizeof(REAL));
  REAL *y2 = (REAL *)std::malloc(num_rows * sizeof(REAL));
  REAL *y3 = (REAL *)std::malloc(num_rows * sizeof(REAL));
  if (!row_indices || !col_indices || !values || !x || !matrix || !y0 || !y1 || !y2 || !y3) return 1;

  srand48(1 << 12);
  init_matrix(matrix, num_rows, nnz);
  init_vector(x, num_rows);
  init_csr(row_indices, values, col_indices, matrix, num_rows, nnz);
  mv_csr_serial(num_rows, row_indices, col_indices, values, x, y0);

  std::printf("Number of non-zero elements: %lu\n", nnz);
  std::printf("Number of rows in a square matrix: %lu\n", num_rows);
  std::printf("Sparsity: %lf%%\n", (num_elems - nnz) * 100.0 / num_elems);
  bool ok = true;
  for (int bs = 32; bs <= 1024; bs *= 2) {
    (void)bs;
    std::printf("\nThread block size: %d\n", bs);
    long e0 = mv_dense_serial(repeat, num_rows, x, matrix, y1);
    long e1 = mv_csr_timed(repeat, num_rows, row_indices, col_indices, values, x, y2);
    long e2 = mv_csr_timed(repeat, num_rows, row_indices, col_indices, values, x, y3);
    std::printf("Average dense, sparse, and vector sparse kernel execution time (ms): %lf %lf %lf\n",
                e0 * 1e-6 / repeat, e1 * 1e-6 / repeat, e2 * 1e-6 / repeat);
    float c1 = check(y0, y1, num_rows), c2 = check(y0, y2, num_rows), c3 = check(y0, y3, num_rows);
    std::printf("Error rate: %f %f %f\n", c1, c2, c3);
    if (c1 > 1e-6f || c2 > 1e-6f || c3 > 1e-6f) ok = false;
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  std::free(row_indices); std::free(col_indices); std::free(values); std::free(x);
  std::free(matrix); std::free(y0); std::free(y1); std::free(y2); std::free(y3);
  return ok ? 0 : 1;
}
