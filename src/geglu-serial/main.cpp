#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "reference.h"

template <typename scalar_t>
static void geglu_serial(scalar_t *out, const scalar_t *x_and_gate, int64_t n, int dim_last)
{
  for (int i = 0; i < n; i++) {
    for (int d = 0; d < dim_last; d++) {
      scalar_t ux = x_and_gate[(i * 2 + 0) * dim_last + d];
      scalar_t ug = x_and_gate[(i * 2 + 1) * dim_last + d];
      out[i * dim_last + d] = ux * gelu_reference(ug);
    }
  }
}

int main(int argc, char *argv[]) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  std::default_random_engine generator(123);
  std::uniform_real_distribution<float> distribution(-6.f, 6.f);

  float *x_and_gate, *output, *output_ref;
  for (int batch = 1; batch <= 4; batch = batch * 4) {
    for (int shape = 128; shape <= 512; shape = shape * 2) {
      int dim_last = 1280;
      uint64_t nelems = (uint64_t)batch * shape * dim_last * 2;
      x_and_gate = (float*) malloc(nelems * sizeof(float));
      output_ref = (float*) malloc((nelems / 2) * sizeof(float));
      output = (float*) malloc((nelems / 2) * sizeof(float));

      for (uint64_t i = 0; i < nelems; i++)
        x_and_gate[i] = distribution(generator);
      geglu_reference(output_ref, x_and_gate, batch * shape, dim_last);
      geglu_serial(output, x_and_gate, batch * shape, dim_last);

      bool ok = true;
      for (uint64_t i = 0; i < nelems / 2; i++) {
        if (fabsf(output[i] - output_ref[i]) > 1e-3f) {
          ok = false;
          break;
        }
      }
      printf("%s\n", ok ? "PASS" : "FAIL");

      free(x_and_gate);
      free(output);
      free(output_ref);
    }
  }

  const int perf_batch = 1;
  const int perf_shape = 512;
  const int perf_dim_last = 1280;
  uint64_t nelems = (uint64_t)perf_batch * perf_shape * perf_dim_last * 2;
  x_and_gate = (float*) malloc(nelems * sizeof(float));
  output = (float*) malloc((nelems / 2) * sizeof(float));
  for (uint64_t i = 0; i < nelems; i++)
    x_and_gate[i] = distribution(generator);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++)
    geglu_serial(output, x_and_gate, perf_batch * perf_shape, perf_dim_last);
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Batch size: %d, sequence length: %d, hidden dimension: %d\n",
         perf_batch, perf_shape, perf_dim_last);
  printf("Average execution time of GeGLU kernel: %f (us)\n", (time * 1e-3f) / repeat);

  free(x_and_gate);
  free(output);
  return 0;
}
