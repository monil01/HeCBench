#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <type_traits>
#include <vector>

template <typename data_t>
data_t magnitude(const data_t &v) {
  return std::abs(v);
}

template <typename data_t>
bool solve_linear_system(const data_t *a_col_major, const data_t *b,
                         data_t *x, int n) {
  std::vector<data_t> a(n * n);
  std::vector<data_t> rhs(n);
  for (int row = 0; row < n; row++) {
    rhs[row] = b[row];
    for (int col = 0; col < n; col++) {
      a[row * n + col] = a_col_major[col * n + row];
    }
  }

  for (int k = 0; k < n; k++) {
    int pivot = k;
    auto pivot_abs = std::abs(a[k * n + k]);
    for (int row = k + 1; row < n; row++) {
      auto candidate = std::abs(a[row * n + k]);
      if (candidate > pivot_abs) {
        pivot = row;
        pivot_abs = candidate;
      }
    }
    if (pivot_abs == 0) {
      return false;
    }
    if (pivot != k) {
      for (int col = k; col < n; col++) {
        std::swap(a[k * n + col], a[pivot * n + col]);
      }
      std::swap(rhs[k], rhs[pivot]);
    }

    for (int row = k + 1; row < n; row++) {
      data_t factor = a[row * n + k] / a[k * n + k];
      a[row * n + k] = data_t{};
      for (int col = k + 1; col < n; col++) {
        a[row * n + col] -= factor * a[k * n + col];
      }
      rhs[row] -= factor * rhs[k];
    }
  }

  for (int row = n - 1; row >= 0; row--) {
    data_t sum = rhs[row];
    for (int col = row + 1; col < n; col++) {
      sum -= a[row * n + col] * x[col];
    }
    x[row] = sum / a[row * n + row];
  }
  return true;
}

template <typename data_t, typename real_t = decltype(std::real((data_t)0)),
          bool is_real = std::is_same_v<data_t, real_t>>
int run_gels_batch_example(const int repeat) {
  const int64_t m = 5, n = 5, nrhs = 1, lda = m, stride_a = n * lda, ldb = m,
                stride_b = nrhs * ldb, batch_size = 2;

  auto v = [](real_t arg) {
    if constexpr (is_real)
      return arg;
    else
      return data_t{0, arg};
  };

  data_t A[] = {
      v(1.0), v(0.0), v(0.0), v(0.0), v(0.0),
      v(1.0), v(0.2), v(-0.4), v(-0.4), v(-0.8),
      v(1.0), v(0.6), v(-0.2), v(0.4), v(-1.2),
      v(1.0), v(1.0), v(-1.0), v(0.6), v(-0.8),
      v(1.0), v(1.8), v(-0.6), v(0.2), v(-0.6),
      v(0.2), v(-0.4), v(-0.4), v(-0.8), v(0.0),
      v(0.4), v(0.2), v(0.8), v(-0.4), v(0.0),
      v(0.4), v(-0.8), v(0.2), v(0.4), v(0.0),
      v(0.8), v(0.4), v(-0.4), v(0.2), v(0.0),
      v(0.0), v(0.0), v(0.0), v(0.0), v(1.0)};

  data_t B[] = {
      v(5.0), v(3.6), v(-2.2), v(0.8), v(-3.4),
      v(1.8), v(-0.6), v(0.2), v(-0.6), v(1.0),
  };

  data_t X[] = {
      1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
  };

  long time = 0;
  std::vector<data_t> result(stride_b * batch_size);
  for (int iter = 0; iter <= repeat; iter++) {
    auto start = std::chrono::steady_clock::now();
    bool ok = true;
    for (int batch = 0; batch < batch_size; batch++) {
      ok &= solve_linear_system(A + batch * stride_a, B + batch * stride_b,
                                result.data() + batch * stride_b, n);
    }
    auto end = std::chrono::steady_clock::now();
    if (!ok) {
      printf("> ERROR: serial GELS solve failed..\n");
      return 1;
    }
    if (iter != 0) {
      time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    }
  }
  printf("Average kernel execution time : %f (us)\n", (time * 1e-3f) / repeat);

  const real_t bound = std::is_same_v<real_t, float> ? 1e-6 : 1e-8;
  bool passed = true;

  printf("Results:\n");
  auto print = [](data_t &value) {
    if constexpr (is_real)
      printf("%6.2f", value);
    else
      printf("<%6.2f,%6.2f> ", value.real(), value.imag());
  };
  for (int batch = 0; batch < batch_size; batch++) {
    for (int j = 0; j < n; j++) {
      data_t value = result[batch * stride_b + j];
      data_t residual = value - X[j + batch * m];
      passed = passed && (value == value) &&
               (std::sqrt(std::abs(std::real(residual * residual))) < bound);
      print(value);
    }
    printf("\n");
  }

  if (passed) {
    printf("Calculations successfully finished\n");
  } else {
    printf("ERROR: results mismatch!\n");
    printf("Expected:\n");
    for (int batch = 0; batch < batch_size; batch++) {
      for (int j = 0; j < m; j++) {
        print(X[j + batch * m]);
      }
      printf("\n");
    }
    return 1;
  }

  return 0;
}

void print_info() {
  std::cout << "" << std::endl;
  std::cout << "########################################################################" << std::endl;
  std::cout << "# Batched strided GELS example:" << std::endl;
  std::cout << "# " << std::endl;
  std::cout << "# Computes least squares of a batch of matrices and right hand sides." << std::endl;
  std::cout << "# Supported floating point type precisions:" << std::endl;
  std::cout << "#   float" << std::endl;
  std::cout << "#   double" << std::endl;
  std::cout << "#   std::complex<float>" << std::endl;
  std::cout << "#   std::complex<double>" << std::endl;
  std::cout << "# " << std::endl;
  std::cout << "########################################################################" << std::endl;
  std::cout << std::endl;
}

int main(int argc, char **argv) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);
  if (repeat <= 0) {
    printf("Repeat must be positive\n");
    return 1;
  }

  print_info();

  bool failed = false;

  std::cout << "Running with single precision real data type:" << std::endl;
  failed |= run_gels_batch_example<float>(repeat);

  std::cout << "Running with single precision complex data type:" << std::endl;
  failed |= run_gels_batch_example<std::complex<float>>(repeat);

  std::cout << "Running with double precision real data type:" << std::endl;
  failed |= run_gels_batch_example<double>(repeat);

  std::cout << "Running with double precision complex data type:" << std::endl;
  failed |= run_gels_batch_example<std::complex<double>>(repeat);

  return failed;
}
