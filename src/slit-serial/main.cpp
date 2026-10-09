#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

bool is_power_of_two(int n) {
  return n > 0 && (n & (n - 1)) == 0;
}

int log2_exact(int n) {
  int bits = 0;
  while ((1 << bits) < n) {
    ++bits;
  }
  return bits;
}

void fft1d(std::complex<double> *data, int n) {
  for (int i = 1, j = 0; i < n; ++i) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      std::swap(data[i], data[j]);
    }
  }

  for (int len = 2; len <= n; len <<= 1) {
    const double angle = -2.0 * kPi / static_cast<double>(len);
    const std::complex<double> wlen(std::cos(angle), std::sin(angle));
    for (int i = 0; i < n; i += len) {
      std::complex<double> w(1.0, 0.0);
      for (int j = 0; j < len / 2; ++j) {
        const std::complex<double> u = data[i + j];
        const std::complex<double> v = data[i + j + len / 2] * w;
        data[i + j] = u + v;
        data[i + j + len / 2] = u - v;
        w *= wlen;
      }
    }
  }
}

void fft2d(std::vector<std::complex<double>> &data, int n) {
  for (int row = 0; row < n; ++row) {
    fft1d(&data[row * n], n);
  }

  std::vector<std::complex<double>> column(n);
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < n; ++row) {
      column[row] = data[row * n + col];
    }
    fft1d(column.data(), n);
    for (int row = 0; row < n; ++row) {
      data[row * n + col] = column[row];
    }
  }
}

double fft2(const std::vector<std::complex<double>> &input,
            std::vector<std::complex<double>> &output, int n, int repeat) {
  double elapsed_ns = 0.0;
  repeat = repeat > 0 ? repeat : 1;

  for (int iter = 0; iter < repeat; ++iter) {
    output = input;
    const auto start = std::chrono::steady_clock::now();
    fft2d(output, n);
    const auto end = std::chrono::steady_clock::now();
    elapsed_ns +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count();
  }

  return elapsed_ns * 1e-6 / static_cast<double>(repeat);
}

void make_double_slit(std::vector<std::complex<double>> &input,
                      std::vector<double> &real_input, int n) {
  const int slit_height = 4;
  const int slit_width = 2;
  const int slit_dist = 8;

  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const int idx = j * n + i;
      input[idx] = std::complex<double>(0.0, 0.0);
      real_input[idx] = 0.0;
      if ((std::abs(i - n / 2) <= slit_dist + slit_width) &&
          (std::abs(i - n / 2) >= slit_dist) &&
          (std::abs(j - n / 2) <= slit_height)) {
        input[idx] = std::complex<double>(1.0, 0.0);
        real_input[idx] = 1.0;
      }
    }
  }
}

void reference(const std::vector<double> &input, std::vector<double> &output,
               int n) {
  std::vector<std::complex<double>> data(n * n);
  for (int i = 0; i < n * n; ++i) {
    data[i] = std::complex<double>(input[i], 0.0);
  }

  fft2d(data, n);

  for (int i = 0; i < n * n; ++i) {
    output[i] = std::norm(data[i]);
  }
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::printf("Usage: %s <the transform size in the x and y dimensions> "
                "<repeat>\n",
                argv[0]);
    return 1;
  }

  const int n = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);

  if (!is_power_of_two(n)) {
    std::fprintf(stderr, "Transform size must be a positive power of two.\n");
    return 1;
  }
  if (repeat <= 0) {
    std::fprintf(stderr, "Repeat count must be positive.\n");
    return 1;
  }

  std::printf("Running FFT for %d x %d = %d = 2 ^ %d data points...\n", n, n,
              n * n, log2_exact(n * n));

  std::vector<std::complex<double>> input_data(n * n);
  std::vector<std::complex<double>> fft_data(n * n);
  std::vector<double> output_data(n * n);
  std::vector<double> input_data_ref(n * n);
  std::vector<double> output_data_ref(n * n);

  make_double_slit(input_data, input_data_ref, n);

  const double avg_time = fft2(input_data, fft_data, n, repeat);
  std::printf("Average execution time of FFT: %lf ms\n", avg_time);

  for (int i = 0; i < n * n; ++i) {
    output_data[i] = std::norm(fft_data[i]);
  }

  reference(input_data_ref, output_data_ref, n);

  bool ok = true;
  for (int i = 0; i < n * n; ++i) {
    if (std::fabs(output_data[i] - output_data_ref[i]) > 1e-3) {
      ok = false;
      break;
    }
  }

  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return 0;
}
