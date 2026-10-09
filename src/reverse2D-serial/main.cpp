#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

template <typename IntType>
constexpr IntType ceildiv(IntType a, IntType b) {
  return (a + b - 1) / b;
}

template <typename T>
void reverse_matrix(T* out,
                    const T* in,
                    int nrows,
                    int ncols,
                    bool row_major,
                    bool along_rows) {
  for (int row = 0; row < nrows; ++row) {
    for (int col = 0; col < ncols; ++col) {
      const int dst_row = along_rows ? (nrows - row - 1) : row;
      const int dst_col = along_rows ? col : (ncols - col - 1);
      const int src_idx = row_major ? row * ncols + col : col * nrows + row;
      const int dst_idx = row_major ? dst_row * ncols + dst_col : dst_col * nrows + dst_row;
      out[dst_idx] = in[src_idx];
    }
  }
}

template <typename T>
bool check_reverse(const std::vector<T>& in,
                   const std::vector<T>& out,
                   int nrows,
                   int ncols,
                   bool row_major,
                   bool along_rows) {
  for (int row = 0; row < nrows; ++row) {
    for (int col = 0; col < ncols; ++col) {
      const int dst_row = along_rows ? (nrows - row - 1) : row;
      const int dst_col = along_rows ? col : (ncols - col - 1);
      const int src_idx = row_major ? row * ncols + col : col * nrows + row;
      const int dst_idx = row_major ? dst_row * ncols + dst_col : dst_col * nrows + dst_row;
      if (out[dst_idx] != in[src_idx]) {
        return false;
      }
    }
  }
  return true;
}

template <typename T>
bool eval_case(const std::vector<T>& input,
               std::vector<T>& output,
               bool row_major,
               bool along_rows,
               int nrows,
               int ncols,
               int repeat) {
  std::printf("\nInput matrix is %s major and reverse along %s\n",
              row_major ? "row" : "column", along_rows ? "rows" : "columns");

  long long elapsed_ns = 0;
  for (int i = 0; i < repeat; ++i) {
    auto start = std::chrono::steady_clock::now();
    reverse_matrix(output.data(), input.data(), nrows, ncols, row_major, along_rows);
    auto end = std::chrono::steady_clock::now();
    elapsed_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  }

  const bool ok = check_reverse(input, output, nrows, ncols, row_major, along_rows);
  std::printf("Average kernel execution time: %f (ms)\n",
              elapsed_ns * 1e-6 / static_cast<double>(repeat));
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok;
}

template <typename T>
bool eval(int nrows, int ncols, int repeat) {
  const size_t matrix_size = static_cast<size_t>(nrows) * static_cast<size_t>(ncols);
  std::vector<T> input(matrix_size);
  std::vector<T> output(matrix_size);

  std::default_random_engine generator(123);
  std::uniform_int_distribution<int> distribution(
      0, static_cast<int>(std::min<uint64_t>(255, std::numeric_limits<T>::max())));

  for (size_t i = 0; i < matrix_size; ++i) {
    input[i] = static_cast<T>(distribution(generator));
  }

  bool ok = true;
  ok &= eval_case(input, output, true, true, nrows, ncols, repeat);
  ok &= eval_case(input, output, true, false, nrows, ncols, repeat);
  ok &= eval_case(input, output, false, true, nrows, ncols, repeat);
  ok &= eval_case(input, output, false, false, nrows, ncols, repeat);
  return ok;
}

int main(int argc, char* argv[]) {
  if (argc != 4) {
    std::printf("Usage: ./%s <nrows> <ncols> <iterations>\n", argv[0]);
    return 1;
  }

  const int nrows = std::atoi(argv[1]);
  const int ncols = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);
  if (nrows <= 0 || ncols <= 0 || repeat <= 0) {
    std::printf("nrows, ncols, and iterations must be positive\n");
    return 1;
  }

  bool ok = true;
  std::printf("\nThe size of each matrix element is %zu byte\n", sizeof(unsigned char));
  ok &= eval<unsigned char>(nrows, ncols, repeat);
  std::printf("\nThe size of each matrix element is %zu bytes\n", sizeof(unsigned short));
  ok &= eval<unsigned short>(nrows, ncols, repeat);
  std::printf("\nThe size of each matrix element is %zu bytes\n", sizeof(unsigned int));
  ok &= eval<unsigned int>(nrows, ncols, repeat);
  std::printf("\nThe size of each matrix element is %zu bytes\n", sizeof(unsigned long));
  ok &= eval<unsigned long>(nrows, ncols, repeat);

  return ok ? 0 : 2;
}
