#define main benchmark_entry
#include "main.cpp"
#undef main

static bool independent_check(const std::vector<DATA_TYPE>& original, int n,
                              bool solve, int expected_first_pivot = 0,
                              int expected_info = 0)
{
  auto lu = original;
  std::vector<int> pivots(n);
  const int info = factor(lu.data(),n,pivots.data());
  bool ok = info == expected_info;
  if (expected_first_pivot) ok &= pivots[0] == expected_first_pivot;
  // Independent P*A reconstruction by actual row swaps; no production P,
  // L/U extraction, matrix multiply, or relative-error checker is used.
  std::vector<long double> pa(original.begin(),original.end());
  for (int k = 0; k < n; ++k) {
    ok &= pivots[k] >= k+1 && pivots[k] <= n;
    for (int column = 0; column < n; ++column)
      std::swap(pa[size_t(column)*n+k],pa[size_t(column)*n+pivots[k]-1]);
  }
  long double maximum = 0.;
  for (int column = 0; column < n; ++column)
    for (int row = 0; row < n; ++row) {
      long double product = 0.;
      for (int inner = 0; inner < n; ++inner) {
        const long double l = row == inner ? 1.L : row > inner ? lu[size_t(inner)*n+row] : 0.L;
        const long double u = inner <= column ? lu[size_t(column)*n+inner] : 0.L;
        product += l*u;
      }
      const long double expected = pa[size_t(column)*n+row];
      const long double error = std::fabs(product-expected)/std::max(1.L,std::fabs(expected));
      maximum = std::max(maximum,error);
      ok &= std::isfinite(product) && error <= MAX_ERROR;
    }
  long double solution_error = 0.;
  if (solve && info == 0) {
    std::vector<long double> expected(n), rhs(n,0.), solution(n);
    for (int i = 0; i < n; ++i) expected[i] = (i%7-3)/4.L;
    for (int row = 0; row < n; ++row)
      for (int column = 0; column < n; ++column)
        rhs[row] += (long double)original[size_t(column)*n+row]*expected[column];
    for (int k = 0; k < n; ++k) std::swap(rhs[k],rhs[pivots[k]-1]);
    for (int row = 0; row < n; ++row)
      for (int column = 0; column < row; ++column)
        rhs[row] -= (long double)lu[size_t(column)*n+row]*rhs[column];
    for (int row = n-1; row >= 0; --row) {
      long double value = rhs[row];
      for (int column = row+1; column < n; ++column)
        value -= (long double)lu[size_t(column)*n+row]*solution[column];
      solution[row] = value/lu[size_t(row)*n+row];
      solution_error = std::max(solution_error,std::fabs(solution[row]-expected[row]));
    }
    ok &= std::isfinite(solution_error) && solution_error <= MAX_ERROR;
  }
  std::printf("Independent long-double P*A-L*U relative residual %.12Lg, known-solution error %.12Lg, info %d: %s\n",
              maximum,solution_error,info,ok ? "PASS" : "FAIL");
  return ok;
}

int main()
{
  bool ok = true;
  // A known pivot-demanding matrix, an exact pivot tie and exact singular cases.
  ok &= independent_check({0,1,2, 2,1,0, 1,0,1},3,true,3);
  ok &= independent_check({1,-1, 0,1},2,true,1);
  ok &= independent_check({1,2,4, 2,4,8, 4,8,16},3,false,3,2);
  ok &= independent_check(std::vector<DATA_TYPE>(9,0),3,false,1,1);
  // Source RNG and draw order: independent residuals and solves for the first
  // eight standard 48x48 matrices; independent of source's float verifier.
  std::srand(12345);
  for (int batch = 0; batch < 8; ++batch) {
    std::vector<DATA_TYPE> matrix(size_t(N)*N);
    initRandomMatrix(matrix.data());
    ok &= independent_check(matrix,N,true);
  }
  std::printf("Independent LU reconstruction, pivot/singular semantics and known linear solves: %s\n",ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
