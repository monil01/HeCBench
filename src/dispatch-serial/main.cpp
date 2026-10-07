/*
 * Serial reference for the dispatch benchmark.
 *
 * The accelerator versions measure empty kernel dispatch overhead.  There is
 * no computational kernel to validate, so this CPU version preserves the
 * timing/report structure with an ordinary empty function call.
 */
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

#define WARMUP_RUN_COUNT 100
#define TIMING_RUN_COUNT 1000
#define TOTAL_RUN_COUNT (WARMUP_RUN_COUNT + TIMING_RUN_COUNT)
#define BATCH_SIZE 1000

static void empty_kernel(void) {
}

static void print_timing(const std::string &test,
                         const std::array<float, TOTAL_RUN_COUNT> &results,
                         int batch) {
  float total_us = 0.0f;
  float mean_us = 0.0f;
  float stddev_us = 0.0f;

  for (int i = WARMUP_RUN_COUNT; i < TOTAL_RUN_COUNT; ++i) {
    total_us += (results[i] * 1000.0f) / (float)batch;
  }
  mean_us = total_us / (float)TIMING_RUN_COUNT;

  total_us = 0.0f;
  for (int i = WARMUP_RUN_COUNT; i < TOTAL_RUN_COUNT; ++i) {
    float dev_us = ((results[i] * 1000.0f) / (float)batch) - mean_us;
    total_us += dev_us * dev_us;
  }
  stddev_us = std::sqrt(total_us / (float)TIMING_RUN_COUNT);

  std::printf("\n %s: mean = %.1f us, stddev = %.1f us\n",
              test.c_str(), mean_us, stddev_us);
}

int main(void) {
  std::array<float, TOTAL_RUN_COUNT> results;

  for (int i = 0; i < TOTAL_RUN_COUNT; ++i) {
    auto start = std::chrono::high_resolution_clock::now();
    empty_kernel();
    auto stop = std::chrono::high_resolution_clock::now();
    results[i] = std::chrono::duration<float, std::milli>(stop - start).count();
  }
  print_timing("Enqueue rate", results, 1);

  for (int i = 0; i < TOTAL_RUN_COUNT; ++i) {
    auto start = std::chrono::high_resolution_clock::now();
    empty_kernel();
    auto stop = std::chrono::high_resolution_clock::now();
    results[i] = std::chrono::duration<float, std::milli>(stop - start).count();
  }
  print_timing("Single dispatch latency", results, 1);

  for (int i = 0; i < TOTAL_RUN_COUNT; ++i) {
    auto start = std::chrono::high_resolution_clock::now();
    for (int j = 0; j < BATCH_SIZE; ++j) {
      empty_kernel();
    }
    auto stop = std::chrono::high_resolution_clock::now();
    results[i] = std::chrono::duration<float, std::milli>(stop - start).count();
  }
  print_timing("Batch dispatch latency", results, BATCH_SIZE);

  std::puts("PASS");
  return 0;
}
