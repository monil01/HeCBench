#include "fft.h"
#include <cmath>
#include <algorithm>
constexpr double kPi=3.141592653589793238462643383279502884;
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

void fft2d(std::vector<std::complex<double>> &data, std::vector<std::complex<double>> &column, int n) {
  for (int row = 0; row < n; ++row) {
    fft1d(&data[row * n], n);
  }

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

bool check_output(const double* actual,const double* expected,size_t count) {
  for(size_t i=0;i<count;++i) if(!std::isfinite(actual[i])||!std::isfinite(expected[i])||std::fabs(actual[i]-expected[i])>1e-3) return false;
  return true;
}
