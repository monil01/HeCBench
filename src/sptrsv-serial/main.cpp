#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

typedef double value_type;

static void make_lower_csr(int n, std::vector<int> &row,
                           std::vector<int> &col, std::vector<value_type> &val)
{
  row.assign(n + 1, 0);
  col.clear();
  val.clear();
  for (int i = 0; i < n; ++i) {
    row[i] = (int)col.size();
    int first = i > 3 ? i - 3 : 0;
    for (int j = first; j <= i; ++j) {
      col.push_back(j);
      val.push_back(j == i ? 4.0 + (i % 5) : 0.05 * (1 + ((i + j) % 7)));
    }
  }
  row[n] = (int)col.size();
}

static void matvec_lower(int n, const std::vector<int> &row,
                         const std::vector<int> &col,
                         const std::vector<value_type> &val,
                         const std::vector<value_type> &x,
                         std::vector<value_type> &b)
{
  b.assign(n, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int p = row[i]; p < row[i + 1]; ++p) b[i] += val[p] * x[col[p]];
  }
}

static void sptrsv_serial(int n, const std::vector<int> &row,
                          const std::vector<int> &col,
                          const std::vector<value_type> &val,
                          const std::vector<value_type> &b,
                          std::vector<value_type> &x)
{
  x.assign(n, 0.0);
  for (int i = 0; i < n; ++i) {
    value_type sum = b[i];
    value_type diag = 1.0;
    for (int p = row[i]; p < row[i + 1]; ++p) {
      if (col[p] == i) diag = val[p];
      else sum -= val[p] * x[col[p]];
    }
    x[i] = sum / diag;
  }
}

int main(int argc, char **argv)
{
  if (argc < 2 || argc > 3) {
    std::printf("Usage: %s <repeat> [matrix_size]\n", argv[0]);
    return 1;
  }
  int repeat = std::atoi(argv[1]);
  int n = argc == 3 ? std::atoi(argv[2]) : 2048;
  if (repeat <= 0 || n <= 0) return 1;

  std::vector<int> row, col;
  std::vector<value_type> val;
  std::vector<value_type> x_ref(n), b, x;
  make_lower_csr(n, row, col, val);
  for (int i = 0; i < n; ++i) x_ref[i] = 1.0 + (i % 17) * 0.125;
  matvec_lower(n, row, col, val, x_ref, b);

  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) sptrsv_serial(n, row, col, val, b, x);
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (us)\n", (time * 1e-3) / repeat);

  double ref = 0.0, res = 0.0;
  for (int i = 0; i < n; ++i) {
    ref += std::fabs(x_ref[i]);
    res += std::fabs(x[i] - x_ref[i]);
  }
  res = ref == 0.0 ? res : res / ref;
  std::printf("|x-xref|/|xref| = %8.2e\n", res);
  std::printf("%s\n", res < 1e-10 ? "PASS" : "FAIL");
  return res < 1e-10 ? 0 : 2;
}
