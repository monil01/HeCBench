#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace {

struct Half {
  _Float16 value;

  Half() : value(0.0f) {}
  Half(float v) : value(static_cast<_Float16>(v)) {}
  Half(double v) : value(static_cast<_Float16>(v)) {}

  operator float() const { return value; }
};
static_assert(sizeof(Half) == 2, "original binary16 matrix storage");

Half operator+(Half lhs, Half rhs) {
  return Half(static_cast<float>(lhs) + static_cast<float>(rhs));
}

Half operator*(Half lhs, Half rhs) {
  return Half(static_cast<float>(lhs) * static_cast<float>(rhs));
}

template <typename T>
void gemmBatched_ref(int batchCount,
                     const int M_upper, const int K_upper,
                     const int N_upper, const int M, const int K,
                     const int N, const T alpha, const T beta,
                     const T *A, int lda, const T *B, int ldb, T *C,
                     int ldc) {
  for (int p = 0; p < batchCount; ++p) {
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        // Default cuBLAS math permits intermediates at least as precise as
        // the operands. The serial half path uses FP32 contraction, half I/O.
        using Accum = std::conditional_t<std::is_same_v<T, Half>, float, T>;
        Accum c_mnp = Accum(0.0);
        for (int k = 0; k < K; ++k) {
          c_mnp = c_mnp +
                  Accum(A[p * M_upper * K_upper + m + k * lda]) *
                      Accum(B[p * K_upper * N_upper + k + n * ldb]);
        }
        const int idx = p * M_upper * N_upper + m + n * ldc;
        C[idx] = T(Accum(alpha) * c_mnp + Accum(beta) * Accum(C[idx]));
      }
    }
  }
}

void performance(int m, int n, int k, double avg_time,
                 bool is_integer = false) {
  double total_ops = double(m) * double(n) * double(k) * 2.0;
  double perf = total_ops / avg_time;
  auto scale_string = "G";
  auto unit_string = is_integer ? "OP/s" : "FLOP/s";

  if (perf >= 1000.0) {
    perf /= 1000.0;
    scale_string = "T";
  }

  std::cout << perf << " " << scale_string << unit_string << std::endl;
}

template <typename T>
void gemmBatched(int lower, int upper, int num, int reps, int verbose) {
  if (verbose) {
    std::cout << "initializing inputs" << std::endl;
  }

  std::vector<T> matrices(static_cast<size_t>(upper) * upper * num);
  std::vector<T> vectors(static_cast<size_t>(upper) * num);
  std::vector<T> result(static_cast<size_t>(upper) * num);
  std::vector<T> result_ref(static_cast<size_t>(upper) * num);

  srand48(48);
  for (T &value : matrices) {
    value = T(drand48());
  }

  for (T &value : vectors) {
    value = T(drand48());
  }

  const int lda = upper;
  const int ldb = upper;
  const int ldc = upper;
  const T alpha = T(1.0);
  const T beta = T(0.0);

  for (int size = lower; size <= upper; size++) {
    if (verbose) {
      std::cout << "running with <size x size> x <size x 1> " << size
                << std::endl;
    }

    double sum = 0.0;
    const int m = size;
    const int n = 1;
    const int k = size;

    for (int rep = 0; rep <= reps; rep++) {
      auto start = std::chrono::steady_clock::now();
      gemmBatched_ref(num, upper, upper, 1, m, k, n, alpha, beta,
                      matrices.data(), lda, vectors.data(), ldb,
                      result.data(), ldc);
      auto end = std::chrono::steady_clock::now();
      auto time =
          std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
              .count();
      auto elapsed = time * 1e-3;

      if (rep != 0) {
        sum += elapsed;
      }

      if (verbose) {
        std::cout << "size " << size << ": " << elapsed << " us; "
                  << elapsed / num << " us per operation" << std::endl;
      }
    }

    std::cout << "size " << size << " average execution time: " << sum / reps
              << " us; " << sum / reps / num << " us per operation; "
              << "floating-point operations per second: ";
    performance(m, n, k, 1e3 * (sum / reps / num));

    if constexpr (std::is_same_v<T, double>) {
      gemmBatched_ref(num, upper, upper, 1, m, k, n, alpha, beta,
                      matrices.data(), lda, vectors.data(), ldb,
                      result_ref.data(), ldc);

      for (int i = 0; i < num; i++) {
        for (int j = 0; j < m; j++) {
          if (std::abs(result[i * upper + j] - result_ref[i * upper + j]) >
              1e-6) {
            std::cout << "Mismatch at batch index " << i << ": "
                      << result[i * upper + j]
                      << "!=" << result_ref[i * upper + j] << std::endl;
            break;
          }
        }
      }
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  int status;
  int lower = 2;
  int upper = 100;
  int num = 25000;
  int reps = 10;
  int verbose = 0;

  while ((status = getopt(argc, argv, "l:u:n:r:v")) != -1) {
    switch (status) {
    case 'l':
      lower = strtoul(optarg, nullptr, 0);
      break;
    case 'u':
      upper = strtoul(optarg, nullptr, 0);
      break;
    case 'n':
      num = strtoul(optarg, nullptr, 0);
      break;
    case 'r':
      reps = strtoul(optarg, nullptr, 0);
      break;
    case 'v':
      verbose = 1;
      break;
    default:
      std::cerr << "invalid argument: " << status << std::endl;
      return 1;
    }
  }

  if (lower < 1 || upper < lower || num < 1 || reps < 1) {
    std::cerr << "invalid benchmark bounds" << std::endl;
    return 1;
  }

  std::cout << "running with"
            << " lower: " << lower << " upper: " << upper
            << " num: " << num << " reps: " << reps << std::endl;

  std::cout << ">>>>>>>>>>>>>>> Half precision gemmBatched >>>>>>>>>>>>>>> "
            << std::endl;
  gemmBatched<Half>(lower, upper, num, reps, verbose);
  std::cout << ">>>>>>>>>>>>>>> Single precision gemmBatched >>>>>>>>>>>>>>> "
            << std::endl;
  gemmBatched<float>(lower, upper, num, reps, verbose);
  std::cout << ">>>>>>>>>>>>>>> Double precision gemmBatched >>>>>>>>>>>>>>> "
            << std::endl;
  gemmBatched<double>(lower, upper, num, reps, verbose);

  return 0;
}
