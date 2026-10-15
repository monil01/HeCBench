// ************************************************
// original authors: Lee Howes and David B. Thomas
// ************************************************

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <math.h>
#include <chrono>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include "loopback.h"
#include "kernels.cpp"

int main(int argc, char* argv[]) {
  if (argc != 3) {
    printf("Usage: %s <dump> <repeat>\n", argv[0]);
    return 1;
  }
  // display device results when enabled
  char *tail;
  errno = 0;
  long dump_value = strtol(argv[1], &tail, 10);
  if (errno || tail == argv[1] || *tail || dump_value < INT_MIN || dump_value > INT_MAX) {
    fprintf(stderr, "ERROR: dump must be an integer\n"); return 1;
  }
  errno = 0;
  long repeat_value = strtol(argv[2], &tail, 10);
  if (errno || tail == argv[2] || *tail || repeat_value < 1 || repeat_value > INT_MAX) {
    fprintf(stderr, "ERROR: repeat must be a positive integer\n"); return 1;
  }
  const int dump = static_cast<int>(dump_value);
  const int repeat = static_cast<int>(repeat_value);

  const size_t loopback_size = sizeof(float) * LOOKBACK_NUM_PARAMETER_VALUES;
  const size_t seed_size = sizeof(unsigned int) * TAUSWORTHE_NUM_SEEDS;

  float *lookback_VOL_0 = (float *) malloc(loopback_size);
  float *lookback_A_0 = (float *) malloc(loopback_size);
  float *lookback_A_1 = (float *) malloc(loopback_size);
  float *lookback_A_2 = (float *) malloc(loopback_size);
  float *lookback_S_0 = (float *) malloc(loopback_size);
  float *lookback_EPS_0 = (float *) malloc(loopback_size);
  float *lookback_MU = (float *) malloc(loopback_size);
  float *lookbackSimulationResultsMean = (float *) malloc(loopback_size);
  float *lookbackSimulationResultsVariance = (float *) malloc(loopback_size);
  if (!lookback_VOL_0 || !lookback_A_0 || !lookback_A_1 || !lookback_A_2 ||
      !lookback_S_0 || !lookback_EPS_0 || !lookback_MU ||
      !lookbackSimulationResultsMean || !lookbackSimulationResultsVariance) {
    fprintf(stderr, "ERROR: parameter allocation failed\n"); return 1;
  }

  for (unsigned i = 0; i < LOOKBACK_NUM_PARAMETER_VALUES; i++)
  {
    lookbackSimulationResultsMean[i] = NAN;
    lookbackSimulationResultsVariance[i] = NAN;
    lookback_VOL_0[i] = Rand();
    lookback_A_0[i] = Rand();
    lookback_A_1[i] = Rand();
    lookback_A_2[i] = Rand();
    lookback_S_0[i] = Rand();
    lookback_EPS_0[i] = Rand();
    lookback_MU[i] = Rand();
  }

  unsigned int *tauswortheSeeds = (unsigned int *) malloc(seed_size);
  if (!tauswortheSeeds) { fprintf(stderr, "ERROR: seed allocation failed\n"); return 1; }
  for (unsigned i = 0; i < TAUSWORTHE_NUM_SEEDS; i++)
    tauswortheSeeds[i] = (unsigned)rand() + 16;

  {
    // Execute the Tausworthe version of the lookback option
    const unsigned num_cycles = LOOKBACK_MAX_T;

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      tausworthe_lookback (
         num_cycles,
         tauswortheSeeds,
         lookbackSimulationResultsMean,
         lookbackSimulationResultsVariance,
         lookback_VOL_0,
         lookback_EPS_0,
         lookback_A_0,
         lookback_A_1,
         lookback_A_2,
         lookback_S_0,
         lookback_MU);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time %f (s)\n", (time * 1e-9f) / repeat);
  }

  // Source has no CPU check. Validate full written shape and finite stock
  // statistics after the original timed repeats; never alter path arithmetic.
  unsigned invalid = 0;
  for (unsigned i = 0; i < LOOKBACK_NUM_PARAMETER_VALUES; ++i)
    if (!std::isfinite(lookbackSimulationResultsMean[i]) ||
        !std::isfinite(lookbackSimulationResultsVariance[i]) ||
        lookbackSimulationResultsMean[i] < 0 || lookbackSimulationResultsVariance[i] < 0)
      ++invalid;
  const char *result_path = getenv("LOOPBACK_RESULTS");
  if (result_path) {
    FILE *file = fopen(result_path, "wb");
    if (!file) { fprintf(stderr, "ERROR: cannot open result file\n"); return 1; }
    const bool written = fwrite(lookbackSimulationResultsMean, sizeof(float), LOOKBACK_NUM_PARAMETER_VALUES, file) == LOOKBACK_NUM_PARAMETER_VALUES &&
      fwrite(lookbackSimulationResultsVariance, sizeof(float), LOOKBACK_NUM_PARAMETER_VALUES, file) == LOOKBACK_NUM_PARAMETER_VALUES;
    const bool closed = fclose(file) == 0;
    if (!written || !closed) { fprintf(stderr, "ERROR: result write failed\n"); return 1; }
  }
  printf("%s: all %u lookback mean/variance rows checked\n", invalid ? "FAIL" : "PASS", unsigned(LOOKBACK_NUM_PARAMETER_VALUES));
  if (dump) {
    for (unsigned i = 0; i < LOOKBACK_NUM_PARAMETER_VALUES; i++)
      printf("%d %.3f %.3f\n", i, lookbackSimulationResultsMean[i], 
                              lookbackSimulationResultsVariance[i]);
  }

  free(lookback_VOL_0);
  free(lookback_A_0);
  free(lookback_A_1);
  free(lookback_A_2);
  free(lookback_S_0);
  free(lookback_EPS_0);
  free(lookback_MU);
  free(lookbackSimulationResultsMean);
  free(lookbackSimulationResultsVariance);
  free(tauswortheSeeds);

  return invalid ? 1 : 0;
}
