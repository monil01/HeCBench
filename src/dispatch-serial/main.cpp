/* Copyright (c) 2020 Advanced Micro Devices, Inc. See LICENSE. */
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

#include "kernel.h"
#include "stats.h"
#include "state_io.h"

static bool print_timing(const std::string& test,
                         const std::array<float,TOTAL_RUN_COUNT>& results,
                         int batch,unsigned stage){
  TimingStats stats=timing_stats(results,batch);
  std::printf("\n %s: mean = %.1f us, stddev = %.1f us\n",
              test.c_str(),stats.mean_us,stats.stddev_us);
  return dispatch_state(results,stats,stage,batch);
}

int main(void) {
  std::array<float, TOTAL_RUN_COUNT> results;

  for (int i = 0; i < TOTAL_RUN_COUNT; ++i) {
    auto start = std::chrono::high_resolution_clock::now();
    empty_kernel();
    auto stop = std::chrono::high_resolution_clock::now();
    results[i] = std::chrono::duration<float, std::milli>(stop - start).count();
  }
  if(!print_timing("Enqueue rate",results,1,0))return 1;

  for (int i = 0; i < TOTAL_RUN_COUNT; ++i) {
    auto start = std::chrono::high_resolution_clock::now();
    empty_kernel();
    auto stop = std::chrono::high_resolution_clock::now();
    results[i] = std::chrono::duration<float, std::milli>(stop - start).count();
  }
  if(!print_timing("Single dispatch latency",results,1,1))return 1;

  for (int i = 0; i < TOTAL_RUN_COUNT; ++i) {
    auto start = std::chrono::high_resolution_clock::now();
    for (int j = 0; j < BATCH_SIZE; ++j) {
      empty_kernel();
    }
    auto stop = std::chrono::high_resolution_clock::now();
    results[i] = std::chrono::duration<float, std::milli>(stop - start).count();
  }
  if(!print_timing("Batch dispatch latency",results,BATCH_SIZE,2))return 1;

  return 0;
}
