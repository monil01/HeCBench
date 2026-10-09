#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>

#include "../spsort-sycl/utils.h"

template <typename fp, typename intType>
int sort_sparse_matrix(intType a_nrows, intType a_ncols, intType a_nnz,
                       int repeat) {
  std::vector<fp> m(static_cast<size_t>(a_nrows) * a_ncols);
  init_matrix(m.data(), a_nrows, a_ncols, a_nnz);

  std::vector<intType> ia(a_nrows + 1);
  std::vector<intType> ja(a_nnz);
  std::vector<fp> a(a_nnz);
  init_csr(ia.data(), a.data(), ja.data(), m.data(), a_nrows, a_ncols, a_nnz);

  std::vector<intType> ia_result = ia;
  std::vector<intType> ja_result = ja;
  std::vector<fp> a_result = a;
  shuffle_matrix_data<fp, intType>(ia_result.data(), ja_result.data(),
                                   a_result.data(), a_nrows, a_nnz);

  std::cout << "\n\t\tBasic info of the sparse matrix:\n";
  const fp ave_nnz_per_row = static_cast<fp>(a_nnz) / a_nrows;
  std::cout << "\t\t\tA_nrows = A_ncols = " << a_nrows << std::endl;
  std::cout << "\t\t\tA_nnz   = " << a_nnz << std::endl;

  intType max_nnz_per_row = 0;
  intType min_nnz_per_row = a_nnz;
  for (intType row = 0; row < a_nrows; ++row) {
    const intType loc_nnz_per_row = ia[row + 1] - ia[row];
    max_nnz_per_row = std::max(max_nnz_per_row, loc_nnz_per_row);
    min_nnz_per_row = std::min(min_nnz_per_row, loc_nnz_per_row);
  }
  std::cout << "\t\t\t\tmin_nnz_per_row = " << min_nnz_per_row << std::endl;
  std::cout << "\t\t\t\tave_nnz_per_row = " << ave_nnz_per_row << std::endl;
  std::cout << "\t\t\t\tmax_nnz_per_row = " << max_nnz_per_row << std::endl;
  std::cout << std::endl;

  auto start = std::chrono::steady_clock::now();
  for (int iter = 0; iter < repeat; ++iter) {
    std::vector<intType> sorted_ja = ja_result;
    std::vector<fp> sorted_a = a_result;
    for (intType row = 0; row < a_nrows; ++row) {
      const intType begin = ia_result[row];
      const intType end = ia_result[row + 1];
      std::vector<intType> order(end - begin);
      std::iota(order.begin(), order.end(), begin);
      std::sort(order.begin(), order.end(), [&](intType lhs, intType rhs) {
        return ja_result[lhs] < ja_result[rhs];
      });
      for (intType idx = begin; idx < end; ++idx) {
        const intType src = order[idx - begin];
        sorted_ja[idx] = ja_result[src];
        sorted_a[idx] = a_result[src];
      }
    }
    ja_result.swap(sorted_ja);
    a_result.swap(sorted_a);
  }
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  std::cout << "Average execution time of CSR sort: "
            << (time * 1e-3f) / repeat << " us" << std::endl;

  int error = std::memcmp(ia_result.data(), ia.data(),
                          (a_nrows + 1) * sizeof(intType));
  if (error) {
    std::cout << "Error: row index arrays mismatch" << std::endl;
  }
  if (!error) {
    error = std::memcmp(ja_result.data(), ja.data(), a_nnz * sizeof(intType));
    if (error) std::cout << "Error: column index arrays mismatch" << std::endl;
  }
  if (!error) {
    error = std::memcmp(a_result.data(), a.data(), a_nnz * sizeof(fp));
    if (error) std::cout << "Error: value arrays mismatch" << std::endl;
  }

  if (error == 0)
    std::cout << "csrsort_example test PASSED" << std::endl;
  else
    std::cout << "csrsort_example test FAILED: wrong result" << std::endl;

  return error == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char *argv[]) {
  if (argc != 5) {
    std::cout << "The function sorts the column indices of each row in a sparse MxN matrix" << std::endl;
    std::cout << "The sparse matrix is represented in CSR (Compressed Sparse Row) storage format" << std::endl;
    std::cout << "Usage " << argv[0] << " <M> <N> <nnz> <repeat>" << std::endl;
    std::cout << "nnz is the number of non-zero elements" << std::endl;
    return 1;
  }

  int m = atoi(argv[1]);
  int n = atoi(argv[2]);
  int nnz = atoi(argv[3]);
  int repeat = atoi(argv[4]);
  if (m <= 0 || n <= 0 || nnz < 0 || repeat <= 0 || nnz > m * n) {
    std::cout << "Invalid matrix arguments" << std::endl;
    return 1;
  }

  return sort_sparse_matrix<float, int>(m, n, nnz, repeat);
}
