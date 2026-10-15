#include <complex>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include "kernels.h"
#include "reference.h"
#include "state_io.h"
#include <climits>
#include <cerrno>
#include <cstdlib>

template <typename T>
static void init_p(T *p_real, T *p_imag, int width, int height) {
  double s = 64.0;
  for (int j = 1; j <= height; j++) {
    for (int i = 1; i <= width; i++) {
      // p(i,j)=exp(-((i-180.)**2+(j-300.)**2)/(2*s**2))*exp(im*0.4*(i+j-480.))
      std::complex<T> tmp = std::complex<T>(
        exp(-(pow(i - 180.0, 2.0) + pow(j - 300.0, 2.0)) / (2.0 * pow(s, 2.0))), 0.0) *
        exp(std::complex<T>(0.0, 0.4 * (i + j - 480.0)));

      p_real[(j-1) * width + i-1] = real(tmp);
      p_imag[(j-1) * width + i-1] = imag(tmp);
    }
  }
}

template <typename T>
bool tsa(int width, int height, int repeat) {

  int numel = width * height;
  size_t matrix_size = numel * sizeof(T);

  T * p_real = new T[numel];
  T * p_imag = new T[numel];
  T * h_real = new T[numel];
  T * h_imag = new T[numel];

  // initialize p_real and p_imag matrices
  init_p(p_real, p_imag, width, height);

  // precomputed values
  T a = cos(0.02);
  T b = sin(0.02);

  // compute reference results
  memcpy(h_imag, p_imag, matrix_size);
  memcpy(h_real, p_real, matrix_size);
  reference(h_real, h_imag, a, b, width, height, repeat);

  // thread block / shared memory block width
  static const int BLOCK_X = 16;
  // shared memory block height
  static const int BLOCK_Y = sizeof(T) == 8 ? 32 : 96;
  // thread block height
  static const int STRIDE_Y = 16;

  // halo sizes on each side
  static const int MARGIN_X = 3;
  static const int MARGIN_Y = 4;

  // time step
  static const int STEPS = 1;

  const int teamX = (width + (BLOCK_X - 2 * STEPS * MARGIN_X) - 1) / (BLOCK_X - 2 * STEPS * MARGIN_X);
  const int teamY = (height + (BLOCK_Y - 2 * STEPS * MARGIN_Y) - 1) / (BLOCK_Y - 2 * STEPS * MARGIN_Y);
  int sense = 0;

  // pointers to ping-pong arrays
  T *d_real[2];
  T *d_imag[2];

  d_real[0] = p_real;
  d_real[1] = new T[numel];
  d_imag[0] = p_imag;
  d_imag[1] = new T[numel];

  {
    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      kernel<T, STEPS, BLOCK_X, BLOCK_Y, MARGIN_X, MARGIN_Y, STRIDE_Y>
          (teamX, teamY, a, b, width, height,
           d_real[sense], d_imag[sense], d_real[1-sense], d_imag[1-sense]);
      sense = 1 - sense; // swap
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / repeat);

  }

  // verify
  bool ok = true;
  T *t_real = d_real[sense];
  T *t_imag = d_imag[sense];
  for (int i = 0; i < numel; i++) {
    if (!std::isfinite(t_real[i]) || !std::isfinite(h_real[i]) || fabs(t_real[i] - h_real[i]) > 1e-3) {
      ok = false;
    }
    if (!std::isfinite(t_imag[i]) || !std::isfinite(h_imag[i]) || fabs(t_imag[i] - h_imag[i]) > 1e-3) {
      ok = false;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  if (!write_state(sizeof(T), width, height, repeat, &a, &b, t_real, t_imag, h_real, h_imag)) ok = false;

  delete[] d_real[0];
  delete[] d_imag[0];
  delete[] d_real[1];
  delete[] d_imag[1];
  delete[] h_real;
  delete[] h_imag;
  return ok;
}

#ifndef TSA_NO_MAIN
static bool positive_int(const char *text, int *value) {
  if (!*text) return false;
  errno=0;
  char *end;
  long parsed=strtol(text,&end,10);
  if (errno || *end || parsed<=0 || parsed>INT_MAX) return false;
  *value=(int)parsed;
  return true;
}
int main(int argc, char** argv) {
  int width,height,repeat;
  if (argc!=4 || !positive_int(argv[1],&width) || !positive_int(argv[2],&height) ||
      !positive_int(argv[3],&repeat) ||
      (long long)(height+104LL)*width>INT_MAX ||
      (long long)((width+9LL)/10)*((height+23LL)/24)>INT_MAX) {
    fprintf(stderr,"Usage: %s <positive matrix width> <positive matrix height> <positive repeat> (source int indexing limits)\n",argv[0]);
    return 1;
  }
  printf("TSA in float32\n");
  bool fp32=tsa<float>(width,height,repeat);
  printf("\n");
  printf("TSA in float64\n");
  bool fp64=tsa<double>(width,height,repeat);
  return fp32 && fp64 ? 0 : 1;
}
#endif
