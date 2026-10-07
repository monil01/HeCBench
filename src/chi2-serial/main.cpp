#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "reference.h"

static void chi2_kernel(unsigned int rows, unsigned int cols, int ncases,
                        int ncontrols, const unsigned char *dataT,
                        float *results) {
  (void)rows;
  for (unsigned int col = 0; col < cols; col++) {
    int cases[3] = {1, 1, 1};
    int controls[3] = {1, 1, 1};

    for (int row = 0; row < ncases; row++) {
      unsigned char y = dataT[(size_t)row * cols + col];
      if (y == '0') cases[0]++;
      else if (y == '1') cases[1]++;
      else if (y == '2') cases[2]++;
    }

    for (int row = ncases; row < ncases + ncontrols; row++) {
      unsigned char y = dataT[(size_t)row * cols + col];
      if (y == '0') controls[0]++;
      else if (y == '1') controls[1]++;
      else if (y == '2') controls[2]++;
    }

    int total_cases = cases[0] + cases[1] + cases[2];
    int total_controls = controls[0] + controls[1] + controls[2];
    int total = total_cases + total_controls;
    float chisquare = 0.0f;

    for (int p = 0; p < 3; p++) {
      float expected_total = (float)cases[p] + controls[p];
      float case_expected = total_cases * expected_total / total;
      float control_expected = total_controls * expected_total / total;
      float case_delta = (float)cases[p] - case_expected;
      float control_delta = (float)controls[p] - control_expected;
      chisquare += case_delta * case_delta / case_expected +
                   control_delta * control_delta / control_expected;
    }
    results[col] = chisquare;
  }
}

int main(int argc, char *argv[]) {
  if (argc != 7) {
    std::printf("Usage: %s <rows> <cols> <cases> <controls> <threads> <repeat>\n",
                argv[0]);
    return 1;
  }

  unsigned int rows = (unsigned int)std::atoi(argv[1]);
  unsigned int cols = (unsigned int)std::atoi(argv[2]);
  int ncases = std::atoi(argv[3]);
  int ncontrols = std::atoi(argv[4]);
  int nthreads = std::atoi(argv[5]);
  int repeat = std::atoi(argv[6]);

  std::printf("Individuals=%u SNPs=%u cases=%d controls=%d nthreads=%d\n",
              rows, cols, ncases, ncontrols, nthreads);

  size_t size = (size_t)rows * cols;
  std::printf("Size of the data = %lu\n", (unsigned long)size);

  unsigned char *dataT = (unsigned char *)std::malloc(size);
  float *results = (float *)std::malloc(cols * sizeof(float));
  float *cpu_results = (float *)std::malloc(cols * sizeof(float));
  if (dataT == NULL || results == NULL || cpu_results == NULL) {
    std::printf("ERROR: Memory for data not allocated.\n");
    std::free(dataT);
    std::free(results);
    std::free(cpu_results);
    return 1;
  }

  std::mt19937 gen(19937);
  std::uniform_int_distribution<> distrib(0, 2);
  for (size_t i = 0; i < size; i++) {
    dataT[i] = (unsigned char)(distrib(gen) + '0');
  }

  auto start = std::chrono::high_resolution_clock::now();
  for (int r = 0; r < repeat; r++) {
    chi2_kernel(rows, cols, ncases, ncontrols, dataT, results);
  }
  auto end = std::chrono::high_resolution_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time = %f (s)\n", time * 1e-9f / repeat);

  start = std::chrono::high_resolution_clock::now();
  cpu_kernel(rows, cols, ncases, ncontrols, dataT, cpu_results);
  end = std::chrono::high_resolution_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Host execution time = %f (s)\n", time * 1e-9f);

  int error = 0;
  for (unsigned int k = 0; k < cols; k++) {
    if (std::fabs(cpu_results[k] - results[k]) > 1e-4f) error++;
  }
  std::printf("%s\n", error ? "FAIL" : "PASS");

  std::free(dataT);
  std::free(results);
  std::free(cpu_results);
  return error ? 1 : 0;
}
