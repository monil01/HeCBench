#include <algorithm>
#include <chrono>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <cmath>
#include "kernels.h"
#include "reference.h"
#include "state_io.h"


// Wrapper
template<typename T>
void invokeAddBiasResidualLayerNorm_omp(
          T* out,
    const T* input,
    const T* bias,
    const T* gamma,
    const T* beta,
    float layernorm_eps,
    int m,
    int n,
    int block_size)
{
  generalAddBiasResidualPostLayerNorm_omp<T>(
    out, input, bias, gamma, beta, layernorm_eps, m, n, block_size);
}

template<typename T, int V>
bool layer(int m, int n, int repeat) {

  std::mt19937 gen(19937);
  std::uniform_real_distribution<float> dis(0.f, 1.f);

  const int size = m * n;

  T* h_input  = (T*) malloc(size * sizeof(T));
  T* h_output = (T*) malloc(size * sizeof(T));
  T* h_bias   = (T*) malloc(n * sizeof(T));
  T* h_gamma  = (T*) malloc(n * sizeof(T));
  T* h_beta   = (T*) malloc(n * sizeof(T));
  if (!h_input || !h_output || !h_bias || !h_gamma || !h_beta) {
    fprintf(stderr, "Allocation failed\n");
    free(h_input); free(h_output); free(h_bias); free(h_gamma); free(h_beta);
    return false;
  }
  bool ok = true;

  for (int i = 0; i < size; i++)
    h_input[i] = (T) dis(gen);

  for (int i = 0; i < n; i++) {
    h_bias[i]  = (T) dis(gen);
    h_gamma[i] = (T) dis(gen);
    h_beta[i]  = (T) dis(gen);
  }

  float eps = 1e-6f;
  int block_size = std::min(n, 256);

  {
    // initialize output
    for (int i = 0; i < size; i++) {
      h_output[i] = (T)0;
    }

    T *r_output = (T*) calloc (size, sizeof(T));
    if (!r_output) {
      fprintf(stderr, "Reference allocation failed\n");
      free(h_input); free(h_output); free(h_bias); free(h_gamma); free(h_beta);
      return false;
    }
    for (int i = 0; i < 100; i++) {
      invokeAddBiasResidualLayerNorm_omp<T>(
          h_output, h_input, h_bias, h_gamma, h_beta, eps, m, n, block_size);
      reference<T>(r_output, h_input, h_bias, h_gamma, h_beta, eps, m, n);
    }

    float error_bound = sizeof(T) >= 4 ? 1e-4f : 0.5f;
    for (int i = 0; i < size; i++) {
      if (!std::isfinite(float(h_output[i])) || !std::isfinite(float(r_output[i])) ||
          fabsf(float(h_output[i]) - float(r_output[i])) > error_bound) {
        printf("i=%d %f != %f (ref)\n", i, float(h_output[i]), float(r_output[i]));
        ok = false;
        break;
      }
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    FILE* capture = residualCapture(m, n, repeat, sizeof(T), h_input, h_bias,
                                   h_gamma, h_beta, h_output, r_output);
    if (getenv("RESIDUAL_LN_CAPTURE_DIR") && !capture) {
      fprintf(stderr, "Capture creation/write failed\n");
      ok = false;
    }
    free(r_output);

    auto start = std::chrono::steady_clock::now();

    for (int r = 0; r < repeat; r++) {
      invokeAddBiasResidualLayerNorm_omp<T>(
          h_output, h_input, h_bias, h_gamma, h_beta, eps, m, n, block_size);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    printf("Average execution time (%d x %d): %f us\n",
           m, n, (time * 1e-3f) / repeat);
    if (capture) {
      size_t bytes = size_t(size) * sizeof(T);
      if (fwrite(h_output, 1, bytes, capture) != bytes) ok = false;
      if (fclose(capture)) ok = false;
      if (!ok) fprintf(stderr, "Capture or numerical verification failed\n");
    }
  }

  free(h_input);
  free(h_output);
  free(h_bias);
  free(h_gamma);
  free(h_beta);
  return ok;
}

// Restrict optional verification dimensions without changing the standard run.
static bool positiveInt(const char* text, int& value)
{
  if (!text[0]) return false;
  for (const char* p = text; *p; ++p)
    if (*p < '0' || *p > '9') return false;
  errno = 0;
  char* end = nullptr;
  long parsed = strtol(text, &end, 10);
  if (errno || *end || parsed <= 0 || parsed > INT_MAX) return false;
  value = static_cast<int>(parsed);
  return true;
}

int main(int argc, char* argv[])
{
  if (argc != 2 && argc != 3) {
    printf("Usage: %s <repeat> [batch_rows]\n", argv[0]);
    return 1;
  }

  int repeat = 0;
  int m = 4096;  // original batch size; optional smaller verification dataset
  if (!positiveInt(argv[1], repeat) ||
      (argc == 3 && !positiveInt(argv[2], m)) || m > INT_MAX / 8192) {
    fprintf(stderr, "Expected positive integers and batch_rows <= %d\n", INT_MAX / 8192);
    return 1;
  }
  bool ok = true;

  // The minimum value of n is 256
  for (int n = 256; n <= 8192; n = n * 2) {
    printf("---------------- float32 (version 1) -------------\n");
    if (!layer<float, 1>(m, n, repeat)) ok = false;
    //printf("---------------- float32 (version 2) -------------\n");
    //layer<float, 2>(m, n, repeat);

    printf("---------------- float16 (version 1) -------------\n");
    if (!layer<_Float16, 1>(m, n, repeat)) ok = false;
    //printf("---------------- float16 (version 2) -------------\n");
    //layer<_Float16, 2>(m, n, repeat);

    // not all openmp compiler support the bfloat16 type
    //printf("---------------- bfloat16 (version 1) -------------\n");
    //layer<__bf16, 1>(m, n, repeat);
    //printf("---------------- bfloat16 (version 2) -------------\n");
    //layer<_bf16, 2>(m, n, repeat);
    printf("\n");
  }
  return ok ? 0 : 1;
}
