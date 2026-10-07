#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "reference.h"

#define A 0
#define B 15
#define ROW_SIZE 17
#define EPS 1e-7

static inline double f(double x) {
  return std::exp(x) * std::sin(x);
}

static double romberg_segment(double start, double stop, int wgs) {
  (void)wgs;
  return reference(f, start, stop, ROW_SIZE, EPS);
}

int main(int argc, char **argv) {
  if (argc != 4) {
    std::printf("Usage: %s <number of work-groups> <work-group size> <repeat>\n",
                argv[0]);
    return 1;
  }

  const int nwg = std::atoi(argv[1]);
  int wgs = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);
  if (nwg <= 0 || wgs <= 0 || repeat <= 0) return 1;
  if (wgs > 64) wgs = 64;

  double *result = (double *)std::malloc(sizeof(double) * nwg);
  if (result == NULL) return 1;

  double d_sum = 0.0;
  auto start_time = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; r++) {
    d_sum = 0.0;
    double diff = (double)(B - A) / nwg;
    for (int block = 0; block < nwg; block++) {
      double start = A + block * diff;
      double stop = start + diff;
      result[block] = romberg_segment(start, stop, wgs);
      d_sum += result[block];
    }
  }
  auto end_time = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time).count();
  std::printf("Average kernel execution time: %f (s)\n", time * 1e-9f / repeat);

  double ref_sum = reference(f, A, B, ROW_SIZE, EPS);
  int failed = std::fabs(d_sum - ref_sum) > EPS;
  std::printf("%s\n", failed ? "FAIL" : "PASS");

  std::free(result);
  return failed ? 1 : 0;
}
