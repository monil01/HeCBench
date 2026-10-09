#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

inline void test(double *d, const long int n) {
  for (long i = 0; i < n; ++i) d[i] = d[i] + 1.0;
}

inline int run_pingpong(const char *label) {
  for (int exp = 16; exp <= 22; exp++) {
    long int N = 1L << exp;
    std::vector<double> rank0(N, 0.0);
    std::vector<double> rank1(N, 0.0);

    int loop_count = 50;
    for (int iter = 1; iter <= 5; iter++) {
      rank1 = rank0;
      test(rank1.data(), N);
      rank0 = rank1;
    }
    for (long int i = 0; i < N; i++) {
      if (rank0[i] != 5.0) {
        printf("ERROR: %s pingpong test failed%s\n", label,
               label[0] == 'N' ? ": unexpected value" : "");
        break;
      }
    }

    auto start = std::chrono::steady_clock::now();
    for (int iter = 1; iter <= loop_count; iter++) {
      rank1 = rank0;
      rank0 = rank1;
    }
    auto end = std::chrono::steady_clock::now();
    double elapsed_time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count() *
        1e-9;

    long int num_B = 8 * N;
    double num_GB = static_cast<double>(num_B) / 1.0e9;
    double avg_time_per_transfer = elapsed_time / (2.0 * loop_count);
    if (avg_time_per_transfer == 0.0) avg_time_per_transfer = 1e-12;

    printf("%s: Transfer size (B): %10li, Transfer Time (s): %15.9f, Bandwidth (GB/s): %15.9f\n",
           label, num_B, avg_time_per_transfer,
           num_GB / avg_time_per_transfer);
  }
  return 0;
}
