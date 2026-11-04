#include <chrono>
#include <cstdlib>
#include <iostream>
#include <type_traits>
#include <vector>

template <typename T>
static void rand_matrix(std::vector<T>& m)
{
  for (size_t i = 0; i < m.size(); i++) {
    m[i] = rand() % 2;
  }
}

template <typename T>
static void print_2x2_matrix_values(const std::vector<T>& m, int ld, const char* name)
{
  std::cout << std::endl;
  std::cout << "\t\t\t" << name << " = [ " << static_cast<float>(m[0 * ld + 0])
            << ", " << static_cast<float>(m[1 * ld + 0]) << ", ...\n";
  std::cout << "\t\t\t    [ " << static_cast<float>(m[0 * ld + 1])
            << ", " << static_cast<float>(m[1 * ld + 1]) << ", ...\n";
  std::cout << "\t\t\t    [ ...\n";
  std::cout << std::endl;
}

template <typename T>
static void run_gemm_example(int m, int k, int n, int repeat)
{
  const T alpha = T(2.0);
  const T beta = T(0.5);

  std::vector<T> a(static_cast<size_t>(m) * k);
  std::vector<T> b(static_cast<size_t>(k) * n);
  std::vector<T> c(static_cast<size_t>(m) * n);

  srand(2);
  rand_matrix(a);
  rand_matrix(b);
  rand_matrix(c);

  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; r++) {
    std::vector<T> next = c;
    for (int row = 0; row < m; row++) {
      for (int col = 0; col < n; col++) {
        // CPU implementation of the documented typed GEMM equation. Half
        // inputs/outputs are binary16; this implementation contracts in FP32.
        using Accum = std::conditional_t<std::is_same_v<T, _Float16>, float, T>;
        Accum acc = 0.0;
        for (int inner = 0; inner < k; inner++) {
          acc += static_cast<Accum>(a[row * k + inner]) *
                 static_cast<Accum>(b[inner * n + col]);
        }
        next[row * n + col] = T(static_cast<Accum>(alpha) * acc +
            static_cast<Accum>(beta) * static_cast<Accum>(c[row * n + col]));
      }
    }
    c.swap(next);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average GEMM execution time: %f (us)\n", (time * 1e-3f) / repeat);

  std::cout << "\n\t\tOutputting 2x2 block of A,B,C matrices:" << std::endl;
  print_2x2_matrix_values(c, n, "C");
}

int main(int argc, char** argv)
{
  if (argc != 5) {
    std::printf("Usage: %s <m> <k> <n> <repeat>\n", argv[0]);
    return 1;
  }

  const int m = std::atoi(argv[1]);
  const int k = std::atoi(argv[2]);
  const int n = std::atoi(argv[3]);
  const int repeat = std::atoi(argv[4]);
  if (m < 2 || k < 1 || n < 2 || repeat < 1) {
    return 1;
  }

  std::cout << "\tRunning with half precision data type:" << std::endl;
  run_gemm_example<_Float16>(m, k, n, repeat);

  std::cout << "\tRunning with single precision data type:" << std::endl;
  run_gemm_example<float>(m, k, n, repeat);

  std::cout << "\tRunning with double precision data type:" << std::endl;
  run_gemm_example<double>(m, k, n, repeat);
  return 0;
}
