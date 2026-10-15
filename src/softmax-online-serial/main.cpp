#include <cstdio>
#include <cstdlib>
#include <cassert>
#include "common.h"
#include "reference.h"
#include "kernel.h"
#include "state_io.h"

int main(int argc, char **argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  int kernel_num = 2;
  if (argc > 2 || (argc == 2 && (argv[1][0] < '1' || argv[1][0] > '2' || argv[1][1]))) {
    fprintf(stderr, "Usage: %s [1|2]\n", argv[0]);
    return EXIT_FAILURE;
  }
  if (argc == 2) kernel_num = argv[1][0] - '0';
  srand(0);

  int B = 8;
  int T = 1024;
  int V = 50257;

  // create host memory of random numbers
  float* out = (float*)malloc(B * T * V * sizeof(float));
  float* d_out = (float*)malloc(B * T * V * sizeof(float));
  float* inp = make_random_float(B * T * V);

  if (!out || !d_out || !inp) {
    fprintf(stderr, "softmax allocation failed\n");
    free(out); free(d_out); free(inp);
    return EXIT_FAILURE;
  }

  // make the input less uniformly random: Otherwise, all probabilities will be basically zero,
  // and the tests are not actually meaningful.
  const int* outliers = make_random_int(B * T * 3, V);
  if (!outliers) {
    fprintf(stderr, "softmax outlier allocation failed\n");
    free(out); free(d_out); free(inp);
    return EXIT_FAILURE;
  }
  int status = EXIT_SUCCESS;
  for(int k = 0; k < 3; ++k) {
    for(int j = 0; j < B * T; ++j) {
      inp[j * V + outliers[j*3 + k]] *= 20;
    }
  }

  if (kernel_num > 1)
    printf("Using kernel online %d\n", kernel_num);
  else
    printf("Using kernel baseline %d\n", kernel_num);

  if (!softmax_state(inp, kernel_num, 0, 0, B*T, V)) { status = 1; goto cleanup; }
  softmax_forward_cpu(out, inp, B * T, V);
  if (!softmax_state(out, kernel_num, 0, 1, B*T, V)) { status = 1; goto cleanup; }
  {
    float max_el = -INFINITY;
    for(int i = 0; i <  B * T * V; ++i) {
      max_el = fmaxf(max_el, out[i]);
    }
    assert(max_el > 1e-4);
    printf("Largest output is: %f\n", max_el);
  }

  {
    // first check the correctness of the kernel
    for (int j = 64; j <= 1024; j = j * 2) {
      int block_size = j;
      printf("Checking block size %d.\n", block_size);
      softmax_forward(kernel_num, d_out, inp, B * T, V, block_size);
      validate_result(d_out, out, "out", B * T * V, 1e-4f);
      if (!softmax_state(d_out, kernel_num, block_size, 2, B*T, V)) { status = 1; goto cleanup; }
    }

    printf("All results match. Starting benchmarks.\n\n");

    // time the kernel at different block sizes
    for (int j = 64; j <= 1024; j = j * 2) {
      int block_size = j;
      int repeat_times = 100;
      float elapsed_time = benchmark_kernel(repeat_times, softmax_forward,
                                            kernel_num, d_out, inp, B * T, V, block_size);
      if (!softmax_state(d_out, kernel_num, block_size, 3, B*T, V)) { status = 1; goto cleanup; }
      printf("block_size %4d | time %.4f ms | per token %.2f µs\n", block_size, elapsed_time, elapsed_time * 1'000 / (B*T));
    }
  }

cleanup:
  // free memory
  free(out);
  free(d_out);
  free(inp);
  free((void*)outliers);

  return status;
}
