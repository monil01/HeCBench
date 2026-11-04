#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <type_traits>
#include <unistd.h>
#include <vector>

using namespace std;

struct half_serial {
  _Float16 value;

  half_serial() : value(static_cast<_Float16>(0.0f)) {}
  half_serial(_Float16 v) : value(v) {}
  half_serial(float v) : value(static_cast<_Float16>(v)) {}
  half_serial(double v) : value(static_cast<_Float16>(v)) {}

  operator float() const { return static_cast<float>(value); }
};
static_assert(sizeof(half_serial) == 2, "original binary16 matrix storage");

template <typename T>
void performance(int m, int n, int k, double avg_time, bool is_integer = false) {
  double total_ops = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) * 2.0;
  double perf = total_ops / avg_time;
  auto scale_string = "G";
  auto unit_string = is_integer ? "OP/s" : "FLOP/s";

  if (perf >= 1000.0) {
    perf /= 1000.0;
    scale_string = "T";
  }

  cout << perf << " " << scale_string << unit_string << endl;
}

template <typename T>
void gemmBatched_ref(int batchCount,
                     const int M_upper, const int K_upper, const int N_upper,
                     const int M, const int K, const int N,
                     const T alpha, const T beta,
                     const T* A, int lda, const T* B, int ldb, T* C, int ldc) {
  for (int p = 0; p < batchCount; ++p) {
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        // Default cuBLAS math permits intermediates of at least the requested
        // precision. This serial half path uses FP32 contraction, true half I/O.
        using Accum = conditional_t<is_same_v<T, half_serial>, float, T>;
        Accum c_mnp = static_cast<Accum>(0.0);
        for (int k = 0; k < K; ++k) {
          c_mnp += static_cast<Accum>(A[p * M_upper * K_upper + m + k * lda]) *
                   static_cast<Accum>(B[p * K_upper * N_upper + k + n * ldb]);
        }
        C[p * M_upper * N_upper + m + n * ldc] =
            static_cast<T>(static_cast<Accum>(alpha) * c_mnp +
              static_cast<Accum>(beta) * static_cast<Accum>(C[p * M_upper * N_upper + m + n * ldc]));
      }
    }
  }
}

inline half_serial operator+(half_serial a, half_serial b) {
  return half_serial(a.value + b.value);
}

inline half_serial operator*(half_serial a, half_serial b) {
  return half_serial(a.value * b.value);
}

inline half_serial& operator+=(half_serial& a, half_serial b) {
  a.value += b.value;
  return a;
}

template <typename T>
double as_double(T value) {
  return static_cast<double>(value);
}

template <>
double as_double<half_serial>(half_serial value) {
  return static_cast<double>(value.value);
}

template <typename T>
void gemmBatched(int lower, int upper, int num, int reps, int verbose) {
  if (verbose) cout << "initializing inputs" << endl;
  size_t matrices_size = static_cast<size_t>(upper) * upper * num;
  size_t vectors_size = static_cast<size_t>(upper) * num;

  vector<T> matrices(matrices_size);
  vector<T> vectors(vectors_size);
  vector<T> result(vectors_size);
  vector<T> result_ref(vectors_size);

  srand48(48);
  for (size_t i = 0; i < matrices.size(); i++) {
    matrices[i] = static_cast<T>(drand48());
  }

  for (size_t i = 0; i < vectors.size(); i++) {
    vectors[i] = static_cast<T>(drand48());
  }

  int lda = upper;
  int ldb = upper;
  int ldc = upper;

  const T alpha = static_cast<T>(1.0);
  const T beta = static_cast<T>(0.0);

  for (int size = lower; size <= upper; size++) {
    if (verbose) cout << "running with <size x size> x <size x 1> " << size << endl;
    double sum = 0.0;
    const int m = size;
    const int n = 1;
    const int k = size;

    for (int rep = 0; rep <= reps; rep++) {
      fill(result.begin(), result.end(), static_cast<T>(0.0));

      auto start = chrono::steady_clock::now();
      gemmBatched_ref(num, upper, upper, 1, m, k, n, alpha, beta,
                      matrices.data(), lda, vectors.data(), ldb, result.data(), ldc);
      auto end = chrono::steady_clock::now();
      auto time = chrono::duration_cast<chrono::nanoseconds>(end - start).count();
      auto elapsed = time * 1e-3;

      if (rep != 0) sum += elapsed;

      if (verbose) {
        cout << "size " << size << ": " << elapsed << " us; "
             << elapsed / num << " us per operation" << endl;
      }
    }

    cout << "size " << size << " average execution time: " << sum / reps << " us; "
         << sum / reps / num << " us per operation; "
         << "floating-point operations per second: ";
    performance<T>(m, n, k, 1e3 * (sum / reps / num));

    if constexpr (is_same_v<T, double>) {
      fill(result_ref.begin(), result_ref.end(), static_cast<T>(0.0));
      gemmBatched_ref(num, upper, upper, 1, m, k, n, alpha, beta,
                      matrices.data(), lda, vectors.data(), ldb, result_ref.data(), ldc);

      bool mismatch = false;
      for (int i = 0; i < num && !mismatch; i++) {
        for (int j = 0; j < m; j++) {
          double actual = as_double(result[i * upper + j]);
          double expected = as_double(result_ref[i * upper + j]);
          if (fabs(actual - expected) > 1e-6) {
            cout << "Mismatch at batch index " << i << ": " << actual << "!="
                 << expected << endl;
            mismatch = true;
            break;
          }
        }
      }
    }
  }
}

int main(int argc, char** argv) {
  int status;
  int lower = 2;
  int upper = 100;
  int num = 25000;
  int reps = 10;
  int verbose = 0;

  while ((status = getopt(argc, argv, "l:u:n:r:v")) != -1) {
    switch (status) {
    case 'l':
      lower = strtoul(optarg, 0, 0);
      break;
    case 'u':
      upper = strtoul(optarg, 0, 0);
      break;
    case 'n':
      num = strtoul(optarg, 0, 0);
      break;
    case 'r':
      reps = strtoul(optarg, 0, 0);
      break;
    case 'v':
      verbose = 1;
      break;
    default:
      cerr << "invalid argument: " << status << endl;
      exit(1);
    }
  }

  if (lower <= 0 || upper < lower || num <= 0 || reps <= 0) {
    cerr << "invalid dimensions or repeat count" << endl;
    return 1;
  }

  cout << "running with"
       << " lower: " << lower << " upper: " << upper
       << " num: " << num << " reps: " << reps << endl;

  cout << ">>>>>>>>>>>>>>> Half precision gemmBatched >>>>>>>>>>>>>>> " << endl;
  gemmBatched<half_serial>(lower, upper, num, reps, verbose);
  cout << ">>>>>>>>>>>>>>> Single precision gemmBatched >>>>>>>>>>>>>>> " << endl;
  gemmBatched<float>(lower, upper, num, reps, verbose);
  cout << ">>>>>>>>>>>>>>> Double precision gemmBatched >>>>>>>>>>>>>>> " << endl;
  gemmBatched<double>(lower, upper, num, reps, verbose);

  return 0;
}
